"""跨视角观测依赖诊断 (交叉设计, 按帧删除): 恢复被遮挡目标时, 模型是否用到其他视角对该目标的观测。

机制诊断, 不替代独立的几何恢复 benchmark。口径在推理前固定 (docs/specs/ablation-design.md「跨视角依赖诊断」)。

样本: 固定的验证样本 (逐数据集, occluded pass 的确定性遮挡; 遮挡配置与被测臂无关), 每次抽 --pool-S 帧;
Co3D 默认不进主指标 (物体中心场景的两块目标几乎总被同一组帧看到, 交叉设计不可行)。
目标: 同一帧 s* 上两块可恢复目标 T1、T2 (recovery_mask 的连通块, ≥ --min-target-px), 几何上看得到它们的帧 K1、K2
(GT 投影 + 对称 z-buffer, 不论该处是否被遮挡)。三种条件只改变输入帧集合, 不新增遮挡:
  A   全部帧 (参考);
  B1  删除 K1, T1 无支持而 T2 保留 K2∖K1 的支持;
  B2  删除 K2, 反之。
B1、B2 删除帧数补齐 (从看不到 T1、T2 的帧中选, 使两条件的删除集协变量与剩余覆盖率最接近), 帧数相同,
保留 s* 与帧 0 (参考坐标; 帧 0 看得到任一目标且不是 s* 时换候选), 保持原帧顺序。补齐后重新验证完整的 2×2 支持关系:
B1 中 T1 几何与输入支持均为 0、T2 输入支持 ≥ --min-support; B2 对称。两条件剩余帧对 s* 的覆盖率之差
≤ MAX_COVERAGE_DIFF 为入选条件 (不满足换目标对 / s*), 以免一个条件系统性地保留更多视角。
指标: s* 的深度按 s* 自身可见有效像素 (各条件相同) 的中位数比例对齐后的 AbsRel e(区域, 条件)。主指标为交叉交互项
  I_T = ½ [(e(T1,B1) − e(T1,B2)) + (e(T2,B2) − e(T2,B1))]
(> 0: 目标在失去自身观测帧时变差, 超出同一删帧对另一目标的影响)。辅助对照为两目标周边未遮挡环带 (2–16 px,
不含另一目标的邻域及两环重叠处) 的同式交互项 I_ring, 以及 log 比值版本; completion 臂另测 RGB 交互项。
交互项抵消条件的整体退化与目标的固有难度, 不保证消除局部视角混杂 (删 K1 也会删掉 T1 周边的近邻视角),
故同时报告 I_ring 与逐样本 B1/B2 协变量差的分布。
样本身份 (数据集、序列、帧号、s*、两目标、两条件删除集) 只取决于数据与种子, --compare 在 checkpoint 间配对比较。

  python eval/cross_view_reliance.py --ckpt <ckpt> --ablation A3 --out <json>
  python eval/cross_view_reliance.py --dry-run --out <json>          # 只筛样本 (无需 GPU)
  python eval/cross_view_reliance.py --compare A0ft=<json> A1=<json> A3=<json> --out <json>
  python eval/cross_view_reliance.py --merge <json> <json> ... --out <json>   # 合并按数据集分开跑的结果
GPU 作业的推理用 --sample-cache: 先在 CPU 节点用 --dry-run --plan-cache P --sample-cache D 把入选样本落盘
(数据加载约 1 分钟/样本, 在 GPU 作业里现场加载会使 GPU 长时间空闲而被集群回收), 推理时只读 D。
(在 training/ 下运行, PYTHONPATH=repo, OCCAM_DATA_ROOT 指向数据)
"""
import argparse
import itertools
import json
import math
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]

# ---- 固定口径 (改动需同步文档并重跑所有臂)
RING_PX = (2, 16)
OVERLAP_STRIDE = 4
MAX_COMPONENTS = 6
DATA_ABLATION = "A1"  # 只用于构造验证数据 (遮挡开启); 与被测臂无关, 各臂样本一致
EXCLUDE_DATASETS = ("co3d",)
# 删除集平衡: 协变量均值差 / 尺度 的平方和 + 剩余覆盖率差
COVARIATES = {"baseline": 0.1, "angle_deg": 5.0, "overlap": 0.05, "log_sharpness": 0.2, "occ_frac": 0.05}
COVERAGE_SCALE = 0.02
MAX_COVERAGE_DIFF = 0.2  # 入选条件: |coverage_B1 − coverage_B2| ≤ 此值 (否则换目标对 / s*, 都不满足则拒绝)
CONDS = ("A", "B1", "B2")


def dilate(mask, px):
    if px <= 0:
        return mask
    k = 2 * px + 1
    return F.max_pool2d(mask.float()[:, None], k, stride=1, padding=px)[:, 0] > 0


def target_components(mask, min_px, k=MAX_COMPONENTS):
    """recovery_mask[s*] 中 ≥ min_px 的连通块, 按面积降序, 至多 k 个。"""
    from scipy import ndimage
    lab, n = ndimage.label(mask.numpy())
    if n == 0:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    return [torch.from_numpy(lab == i + 1) for i in np.argsort(-sizes, kind="stable") if sizes[i] >= min_px][:k]


def seen_by_frame(s, ys, xs, smp, ok, z_tol=0.05):
    """[S, N] bool: 帧 s 像素 (ys, xs) 的 GT 点是否被帧 t 观测 (投影 + 对称 z-buffer, 观测像素满足 ok)。"""
    from data.occlusion.recovery import visible_in_other_frames
    S = ok.shape[0]
    out = torch.zeros(S, ys.numel(), dtype=torch.bool)
    for t in range(S):
        if t == s:
            continue
        only_t = torch.zeros_like(ok)
        only_t[t] = ok[t]
        out[t] = visible_in_other_frames(s, ys, xs, smp["world_points"], smp["extrinsics"], smp["intrinsics"],
                                         smp["depths"], only_t, z_tol)
    return out


def support(s, T, smp, keep, input_obs):
    """T 中被 keep 帧观测到的像素比例; input_obs 时观测像素还须未被输入遮挡。"""
    from data.occlusion.recovery import visible_in_other_frames
    ys, xs = T.nonzero(as_tuple=True)
    ok = smp["point_masks"].bool()
    if input_obs:
        ok = ok & ~smp["occlusion_mask"].bool()
    m = torch.zeros(ok.shape[0], dtype=torch.bool)
    m[list(keep)] = True
    found = visible_in_other_frames(s, ys, xs, smp["world_points"], smp["extrinsics"], smp["intrinsics"],
                                    smp["depths"], ok & m[:, None, None])
    return float(found.float().mean())


def frame_covariates(s, exclude, smp):
    """各帧相对 s* 的协变量, 以及各帧对 s* 可见有效像素 (exclude 以外, 步长采样) 的观测向量 V [S, M]。"""
    ext = smp["extrinsics"].double()
    R, t = ext[:, :, :3], ext[:, :, 3]
    centers = -(R.transpose(1, 2) @ t[..., None])[..., 0]
    valid, occ = smp["point_masks"].bool(), smp["occlusion_mask"].bool()
    vis_s = valid[s] & ~occ[s] & ~exclude
    scale = float(smp["depths"][s][valid[s]].median()) if valid[s].any() else 1.0
    sub = torch.zeros_like(vis_s)
    sub[::OVERLAP_STRIDE, ::OVERLAP_STRIDE] = True
    ys, xs = (vis_s & sub).nonzero(as_tuple=True)
    V = seen_by_frame(s, ys, xs, smp, valid & ~occ) if ys.numel() else torch.zeros(valid.shape[0], 0, dtype=torch.bool)
    gray = smp["clean_images"].float().mean(1, keepdim=True)
    lap = F.conv2d(gray, torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3))
    cov = {}
    for j in range(valid.shape[0]):
        cosang = ((R[j] @ R[s].T).trace() - 1) / 2
        cov[j] = dict(baseline=float((centers[j] - centers[s]).norm()) / max(scale, 1e-6),
                      angle_deg=float(torch.rad2deg(torch.arccos(cosang.clamp(-1, 1)))),
                      overlap=float(V[j].float().mean()) if V.shape[1] else 0.0,
                      log_sharpness=float(torch.log(lap[j].var() + 1e-12)),
                      occ_frac=float(occ[j].float().mean()))
    return cov, V


def set_stats(removed, cov, V, keep):
    """删除集的协变量均值与剩余帧对 s* 的覆盖率。"""
    st = {k: float(np.mean([cov[j][k] for j in removed])) for k in COVARIATES}
    st["coverage_remaining"] = float(V[list(keep)].any(0).float().mean()) if V.shape[1] else 0.0
    return st


def imbalance(st1, st2):
    d = sum(((st1[n] - st2[n]) / sc) ** 2 for n, sc in COVARIATES.items())
    return d + ((st1["coverage_remaining"] - st2["coverage_remaining"]) / COVERAGE_SCALE) ** 2


def pad_removal(small, large, free, cov, V, S, rng, max_subsets=5000):
    """给删除较少的一侧从 free 中补删 |large|−|small| 帧, 选使两条件最平衡的组合; 返回 (补齐后的集合, 不平衡度)。"""
    pad = len(large) - len(small)
    st_large = set_stats(large, cov, V, [t for t in range(S) if t not in large])
    combos = itertools.combinations(sorted(free), pad)
    if math.comb(len(free), pad) > max_subsets:
        combos = {tuple(sorted(rng.choice(sorted(free), pad, replace=False).tolist())) for _ in range(max_subsets)}
    best, best_d = None, float("inf")
    for c in combos:
        r = set(small) | set(c)
        d = imbalance(set_stats(r, cov, V, [t for t in range(S) if t not in r]), st_large)
        if d < best_d:
            best, best_d = r, d
    return best, best_d


def ring_masks(T1, T2, vis):
    """两目标周边的未遮挡环带, 不含另一目标的邻域, 两环重叠处从两环中都去掉。"""
    def ring(T):
        return dilate(T[None], RING_PX[1])[0] & ~dilate(T[None], RING_PX[0])[0] & vis
    r1 = ring(T1) & ~dilate(T2[None], RING_PX[0])[0]
    r2 = ring(T2) & ~dilate(T1[None], RING_PX[0])[0]
    return r1 & ~r2, r2 & ~r1


def build_plan(smp, rng, min_target_px=500, min_support=0.5, min_frames=2):
    """选 s*、T1、T2 与 B1 / B2 的删除集并验证 2×2 支持关系; 返回 (plan, None) 或 (None, 拒绝原因)。"""
    rec = smp["recovery_mask"].bool()
    valid, occ = smp["point_masks"].bool(), smp["occlusion_mask"].bool()
    S = rec.shape[0]
    reason = "no_two_targets"
    for s in rec.flatten(1).sum(1).argsort(descending=True, stable=True).tolist():
        comps = target_components(rec[s], min_target_px)
        if len(comps) < 2:
            continue
        Ks = []
        for T in comps:
            ys, xs = T.nonzero(as_tuple=True)
            geo = seen_by_frame(s, ys, xs, smp, valid)
            Ks.append({t for t in range(S) if t != s and geo[t].any()})
        cov = V = None
        best = None
        for i, j in itertools.combinations(range(len(comps)), 2):
            K1, K2 = Ks[i], Ks[j]
            if not (K1 - K2) or not (K2 - K1):
                reason = "targets_seen_by_same_frames"
                continue
            if s != 0 and 0 in (K1 | K2):
                reason = "frame0_sees_target"
                continue
            free = [t for t in range(S) if t not in (K1 | K2) and t not in (0, s)]
            if len(free) < abs(len(K1) - len(K2)) or S - max(len(K1), len(K2)) < min_frames:
                reason = "cannot_equalize"
                continue
            if cov is None:
                cov, V = frame_covariates(s, torch.stack(comps).any(0), smp)
            if len(K1) == len(K2):
                r1, r2 = set(K1), set(K2)
                bal = imbalance(set_stats(r1, cov, V, [t for t in range(S) if t not in r1]),
                                set_stats(r2, cov, V, [t for t in range(S) if t not in r2]))
            elif len(K1) < len(K2):
                (r1, bal), r2 = pad_removal(K1, K2, free, cov, V, S, rng), set(K2)
            else:
                r1, (r2, bal) = set(K1), pad_removal(K2, K1, free, cov, V, S, rng)
            keep = {"A": list(range(S)), "B1": [t for t in range(S) if t not in r1],
                    "B2": [t for t in range(S) if t not in r2]}
            T1, T2 = comps[i], comps[j]
            # 补齐之后重新验证 2×2 支持关系
            sup = {f"{c}_{tn}_{kind}": support(s, T, smp, keep[c], kind == "input")
                   for c in CONDS for tn, T in (("T1", T1), ("T2", T2)) for kind in ("input", "geometric")}
            ok = (sup["B1_T1_geometric"] == 0 and sup["B1_T1_input"] == 0 and sup["B2_T2_geometric"] == 0
                  and sup["B2_T2_input"] == 0 and sup["B1_T2_input"] >= min_support and sup["B2_T1_input"] >= min_support
                  and len(keep["B1"]) == len(keep["B2"]) and keep["B1"][0] == keep["B2"][0] == 0
                  and s in keep["B1"] and s in keep["B2"])
            if not ok:
                reason = "support_check_failed"
                continue
            st1, st2 = set_stats(r1, cov, V, keep["B1"]), set_stats(r2, cov, V, keep["B2"])
            if abs(st1["coverage_remaining"] - st2["coverage_remaining"]) > MAX_COVERAGE_DIFF:
                reason = "coverage_imbalance"
                continue
            if best is None or bal < best["imbalance"]:
                vis = valid[s] & ~occ[s]
                ring1, ring2 = ring_masks(T1, T2, vis)
                best = dict(s=s, T1=T1, T2=T2, ring1=ring1, ring2=ring2, vis=vis, K1=sorted(K1), K2=sorted(K2),
                            removed_B1=sorted(r1), removed_B2=sorted(r2), keep=keep, support=sup, imbalance=bal,
                            stats_B1=st1, stats_B2=st2,
                            target_px=[int(T1.sum()), int(T2.sum())], ring_px=[int(ring1.sum()), int(ring2.sum())])
        if best is not None:
            return best, None
    return None, reason


PLAN_MASKS = ("T1", "T2", "ring1", "ring2", "vis")
PLAN_FIELDS = ("s", "K1", "K2", "removed_B1", "removed_B2", "keep", "support", "imbalance", "stats_B1", "stats_B2",
               "target_px", "ring_px")


def pack_plan(plan):
    """Plan -> picklable dict (masks bit-packed)."""
    out = {k: plan[k] for k in PLAN_FIELDS}
    out["shape"] = tuple(plan["T1"].shape)
    out["masks"] = {k: np.packbits(plan[k].numpy().astype(bool)) for k in PLAN_MASKS}
    return out


def unpack_plan(packed):
    plan = {k: packed[k] for k in PLAN_FIELDS}
    h, w = packed["shape"]
    for k in PLAN_MASKS:
        plan[k] = torch.from_numpy(np.unpackbits(packed["masks"][k])[: h * w].reshape(h, w).astype(bool))
    return plan


def depth_errors(d, gt, plan):
    """s* 深度: 按 s* 可见有效像素中位数比例对齐 (各条件同一组像素), 返回各评价区域的 AbsRel。"""
    vis = plan["vis"].to(d.device)
    scale = torch.median(gt[vis] / d[vis].clamp(min=1e-6)) if vis.any() else torch.tensor(1.0, device=d.device)
    rel = (d * scale - gt).abs() / gt.clamp(min=1e-6)
    out = {}
    for name in ("T1", "T2", "ring1", "ring2", "vis"):
        m = plan[name].to(d.device)
        out[name] = float(rel[m].mean()) if m.any() else float("nan")
    return out


def run_conditions(model, smp, plan, passes_mask, device):
    s = plan["s"]
    row = {}
    for c in CONDS:
        keep = plan["keep"][c]
        si = keep.index(s)
        idx = torch.tensor(keep)
        pm = smp["occlusion_mask"][idx].float()[None, :, None].to(device) if passes_mask else None
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
            pred = model(images=smp["images"][idx][None].to(device), pixel_mask=pm)
        for k, v in depth_errors(pred["depth"][0, si, ..., 0].float(), smp["depths"][s].to(device), plan).items():
            row[f"absrel_{k}_{c}"] = v
        if "comp_rgb" in pred:
            tgt = smp["clean_images"][s].permute(1, 2, 0).to(device)
            err = (pred["comp_rgb"][0, si].float() - tgt).norm(dim=-1)
            for tn in ("T1", "T2"):
                row[f"rgb_{tn}_{c}"] = float(err[plan[tn].to(device)].mean())
        del pred
    return row


def cached_sample(smp, s):
    """推理所需的最小样本: 全部输入帧与遮挡 mask, s* 的 GT 深度与遮挡前图像 (run_conditions 只用这些)。"""
    return dict(seq_name=smp["seq_name"], ids=[int(i) for i in smp["ids"]], images=smp["images"],
                occlusion_mask=smp["occlusion_mask"], depths={s: smp["depths"][s].clone()},  # clone: 只存这一帧
                clean_images={s: smp["clean_images"][s].clone()})


class _CachedDraws(torch.utils.data.Dataset):
    def __init__(self, composed, entries, seed, pool_S):
        self.composed, self.entries, self.seed, self.pool_S = composed, entries, seed, pool_S

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, j):
        e = self.entries[j]
        smp = self.composed[(self.seed * 1_000_000 + e["draw"], self.pool_S, 1.0)]
        assert (smp["seq_name"], [int(i) for i in smp["ids"]]) == (e["seq"], e["ids"]), f"draw {e['draw']} differs"
        return e["draw"], cached_sample(smp, e["plan"]["s"])


def build_sample_cache(composed, entries, out_dir, a):
    """把 plan cache 中入选样本的推理输入落盘 (<out_dir>/<draw>.pt), 已有的跳过; 验证样本按索引播种, 与 worker 无关。"""
    os.makedirs(out_dir, exist_ok=True)
    todo = [e for e in entries if e["plan"] is not None
            and not os.path.exists(os.path.join(out_dir, f"{e['draw']:05d}.pt"))]
    loader = torch.utils.data.DataLoader(_CachedDraws(composed, todo, a.seed, a.pool_S), batch_size=None,
                                         num_workers=a.workers)
    for draw, smp in loader:
        path = os.path.join(out_dir, f"{draw:05d}.pt")
        torch.save(smp, path + ".tmp")
        os.replace(path + ".tmp", path)
    return len(todo)


def interaction(r, metric, a="T1", b="T2", log=False):
    """½[(e(a,B1) − e(a,B2)) + (e(b,B2) − e(b,B1))]; log 时用对数比值。"""
    e = lambda reg, c: r[f"{metric}_{reg}_{c}"]  # noqa: E731
    vals = [e(a, "B1"), e(a, "B2"), e(b, "B2"), e(b, "B1")]
    if any(math.isnan(v) for v in vals) or (log and min(vals) <= 0):
        return float("nan")
    if log:
        return 0.5 * (math.log(vals[0] / vals[1]) + math.log(vals[2] / vals[3]))
    return 0.5 * ((vals[0] - vals[1]) + (vals[2] - vals[3]))


def bootstrap_ci(x, n_boot=10000, seed=0, q=(2.5, 97.5), strata=None):
    """均值的 percentile bootstrap CI; strata 给定时分层重抽并按层等权 (数据集等权汇总)。"""
    x = np.asarray(x, float)
    keep = ~np.isnan(x)
    rng = np.random.default_rng(seed)
    if strata is None:
        x = x[keep]
        if x.size < 2:
            return [float("nan"), float("nan")]
        means = x[rng.integers(0, x.size, (n_boot, x.size))].mean(1)
    else:
        st = np.asarray(strata)[keep]
        x = x[keep]
        groups = [x[st == g] for g in np.unique(st)]
        if any(g.size < 2 for g in groups):
            return [float("nan"), float("nan")]
        means = np.mean([g[rng.integers(0, g.size, (n_boot, g.size))].mean(1) for g in groups], axis=0)
    return [float(v) for v in np.percentile(means, q)]


def describe(x, strata=None):
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if not ok.any():
        return dict(n=0)
    out = dict(n=int(ok.sum()), mean=float(x[ok].mean()), ci95=bootstrap_ci(x), median=float(np.median(x[ok])),
               p10=float(np.percentile(x[ok], 10)), p90=float(np.percentile(x[ok], 90)),
               frac_positive=float((x[ok] > 0).mean()), mean_abs=float(np.abs(x[ok]).mean()))
    if strata is not None:
        st = np.asarray(strata)
        out["dataset_balanced_mean"] = float(np.mean([x[ok & (st == g)].mean() for g in np.unique(st[ok])]))
        out["dataset_balanced_ci95"] = bootstrap_ci(x, strata=st)
    return out


def interactions(r):
    out = dict(I_T=interaction(r, "absrel"), I_logT=interaction(r, "absrel", log=True),
               I_ring=interaction(r, "absrel", "ring1", "ring2"),
               I_logring=interaction(r, "absrel", "ring1", "ring2", log=True))
    if "rgb_T1_A" in r:
        out["I_rgb"] = interaction(r, "rgb")
    return out


def summarize(rows, balanced=False):
    out = dict(n=len(rows))
    if not rows:
        return out
    strata = [r["dataset"] for r in rows] if balanced else None
    if "absrel_T1_A" in rows[0]:
        inter = [interactions(r) for r in rows]
        out["interaction"] = {k: describe([i[k] for i in inter], strata) for k in inter[0]}
        raw = {}
        for reg, (a, b) in (("T", ("T1", "T2")), ("ring", ("ring1", "ring2"))):
            raw[reg] = dict(
                A=describe([np.mean([r[f"absrel_{a}_A"], r[f"absrel_{b}_A"]]) for r in rows]),
                unsupported=describe([np.mean([r[f"absrel_{a}_B1"], r[f"absrel_{b}_B2"]]) for r in rows]),
                supported=describe([np.mean([r[f"absrel_{a}_B2"], r[f"absrel_{b}_B1"]]) for r in rows]))
        raw["vis"] = {c: describe([r[f"absrel_vis_{c}"] for r in rows]) for c in CONDS}
        raw["vis_B1_minus_B2"] = describe([r["absrel_vis_B1"] - r["absrel_vis_B2"] for r in rows])
        out["raw_error"] = raw
    out["balance_B1_minus_B2"] = {k: describe([r["stats_B1"][k] - r["stats_B2"][k] for r in rows])
                                  for k in list(COVARIATES) + ["coverage_remaining"]}
    out["n_removed"] = describe([len(r["removed_B1"]) for r in rows])
    out["exclusive_frames_min"] = describe([min(len(set(r["K1"]) - set(r["K2"])), len(set(r["K2"]) - set(r["K1"])))
                                            for r in rows])
    out["support"] = {k: dict(min=float(min(r["support"][k] for r in rows)), max=float(max(r["support"][k] for r in rows)),
                              mean=float(np.mean([r["support"][k] for r in rows]))) for k in rows[0]["support"]}
    return out


def sample_key(r):
    return f'{r["dataset"]}|{r["seq"]}|{",".join(map(str, r["ids"]))}|{r["frame"]}|{r["target_px"][0]},{r["target_px"][1]}'


def compare(specs, out_path):
    """各臂交互项的配对比较 (以第一个为基线): 同一样本 (同 s*、T1/T2、删除集) 上 I_arm − I_base。"""
    runs = {}
    for spec in specs:
        label, path = spec.split("=", 1)
        runs[label] = {sample_key(r): r for r in json.load(open(path))["rows"]}
    labels = list(runs)
    base = labels[0]
    result = {}
    for lab in labels[1:]:
        keys = sorted(set(runs[base]) & set(runs[lab]))
        same = lambda k: all(runs[base][k][f] == runs[lab][k][f] for f in ("removed_B1", "removed_B2"))  # noqa: E731
        mismatch = [k for k in keys if not same(k)]
        keys = [k for k in keys if k not in mismatch]
        res = dict(n_paired=len(keys), n_only_base=len(set(runs[base]) - set(runs[lab])),
                   n_only_arm=len(set(runs[lab]) - set(runs[base])), n_plan_mismatch=len(mismatch), scopes={})
        for scope in ["all"] + sorted({runs[base][k]["dataset"] for k in keys}):
            ks = [k for k in keys if scope == "all" or runs[base][k]["dataset"] == scope]
            strata = [runs[base][k]["dataset"] for k in ks] if scope == "all" else None
            ib = [interactions(runs[base][k]) for k in ks]
            ia = [interactions(runs[lab][k]) for k in ks]
            sc = dict(n=len(ks))
            for m in ("I_T", "I_logT", "I_ring"):
                sc[m] = dict(base=describe([x[m] for x in ib], strata), arm=describe([x[m] for x in ia], strata),
                             diff=describe([a[m] - b[m] for a, b in zip(ia, ib)], strata))
            raw = lambda r, c: np.mean([r[f"absrel_T1_{c}"], r[f"absrel_T2_{c}"]])  # noqa: E731
            sc["diff_raw_T_A"] = describe([raw(runs[lab][k], "A") - raw(runs[base][k], "A") for k in ks], strata)
            res["scopes"][scope] = sc
        result[f"{lab}_vs_{base}"] = res
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(dict(runs={s.split("=", 1)[0]: s.split("=", 1)[1] for s in specs}, comparisons=result),
              open(out_path, "w"), indent=1)
    for name, res in result.items():
        a = res["scopes"]["all"]["I_T"]["diff"]
        print(f"{name}: n={res['n_paired']} mismatch={res['n_plan_mismatch']} ΔI_T mean={a.get('mean')} "
              f"ci95={a.get('ci95')} balanced={a.get('dataset_balanced_mean')} {a.get('dataset_balanced_ci95')}")


def write_result(path, meta, sampling, rows):
    used = sorted({r["dataset"] for r in rows})
    summary = {"all": summarize(rows, balanced=True), **{n: summarize([r for r in rows if r["dataset"] == n]) for n in used}}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(dict(**meta, sampling=sampling, summary=summary, rows=rows), open(path, "w"), indent=1)
    return summary


def merge(paths, out_path):
    """合并按数据集分开跑的结果 (口径须一致, 数据集不重复)。"""
    parts = [json.load(open(p)) for p in paths]
    meta = {k: parts[0][k] for k in ("ckpt", "ablation", "passes_mask", "dry_run", "protocol")}
    for p in parts[1:]:
        assert {k: p[k] for k in meta if k != "protocol"} == {k: meta[k] for k in meta if k != "protocol"}, "臂或模式不一致"
        assert {k: v for k, v in p["protocol"].items() if k != "excluded"} == \
            {k: v for k, v in meta["protocol"].items() if k != "excluded"}, "口径不一致"
    sampling = {}
    for p in parts:
        assert not set(p["sampling"]) & set(sampling), "数据集重复"
        sampling.update(p["sampling"])
    meta["protocol"] = dict(meta["protocol"], excluded=sorted(set.intersection(*[set(p["protocol"]["excluded"]) for p in parts])),
                            merged_from=list(paths))
    summary = write_result(out_path, meta, sampling, [r for p in parts for r in p["rows"]])
    print(json.dumps({"n": summary["all"].get("n")}), sampling)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt")
    ap.add_argument("--ablation")
    ap.add_argument("--per-dataset", type=int, default=40)
    ap.add_argument("--max-draws", type=int, default=3, help="每个数据集最多抽 per_dataset × max_draws 次")
    ap.add_argument("--pool-S", type=int, default=24)
    ap.add_argument("--min-target-px", type=int, default=500)
    ap.add_argument("--min-support", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-datasets", nargs="*", default=list(EXCLUDE_DATASETS))
    ap.add_argument("--compare", nargs="+", metavar="LABEL=JSON")
    ap.add_argument("--dry-run", action="store_true", help="只筛样本与删除集, 不推理 (无需 GPU)")
    ap.add_argument("--merge", nargs="+", metavar="JSON", help="合并按数据集分开跑的结果")
    ap.add_argument("--plan-cache", help="目录: 每个数据集的样本与删帧方案缓存 (<数据集>.pt); 没有就构建并写入, 有就复用")
    ap.add_argument("--require-plan-cache", action="store_true",
                    help="缓存缺失时报错退出, 不在 GPU 作业里现场构建 (CPU 密集, GPU 空闲会被集群回收)")
    ap.add_argument("--sample-cache", help="目录: 入选样本的推理输入 (<数据集>/<draw>.pt); 与 --dry-run 一起用时构建"
                                           " (需要 plan cache), 推理时只从这里读, 缺失报错")
    ap.add_argument("--workers", type=int, default=8, help="构建 sample cache 的数据加载进程数")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare, a.out)
    if a.merge:
        return merge(a.merge, a.out)
    assert a.dry_run or (a.ckpt and a.ablation), "--ckpt 与 --ablation 必填 (或用 --compare / --dry-run)"

    from hydra.utils import instantiate
    from data.composed_dataset import _val_occlusion_seed
    from eval.runner import build_cfg, load_for_eval
    from train_utils.data_roots import apply_fast_data_roots
    print(f"[data] fast copies: {apply_fast_data_roots()}", flush=True)

    import torch.distributed as dist
    if not dist.is_initialized():  # 数据加载器的 DistributedSampler 需要进程组; 单进程即可
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        if "MASTER_PORT" not in os.environ:  # 同一节点并行跑多份诊断时不能共用固定端口
            import socket
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                os.environ["MASTER_PORT"] = str(sock.getsockname()[1])
        dist.init_process_group("gloo", rank=0, world_size=1)
    device, model, passes_mask = "cuda", None, None
    if not a.dry_run:
        wrapped, _, passes_mask = load_for_eval(a.ckpt, a.ablation, device=device)
        model = wrapped.model.eval()
    data_cfg = build_cfg(DATA_ABLATION, overrides=["occlusion_enabled=true"])
    composed = instantiate(data_cfg.data.val, _recursive_=False).dataset
    composed.val_occlusion = True
    names = [type(d).__name__.replace("Dataset", "").lower() for d in composed.base_dataset.datasets]
    meta = dict(ckpt=a.ckpt, ablation=a.ablation, passes_mask=passes_mask, dry_run=a.dry_run,
                protocol=dict(pool_S=a.pool_S, min_target_px=a.min_target_px, min_support=a.min_support, seed=a.seed,
                              ring_px=list(RING_PX), data_ablation=DATA_ABLATION, excluded=list(a.exclude_datasets),
                              max_coverage_diff=MAX_COVERAGE_DIFF, covariate_scales=COVARIATES, coverage_scale=COVERAGE_SCALE))
    rows, sampling = [], {}
    t0 = time.time()
    for di, name in enumerate(names):
        if name in a.exclude_datasets:
            continue
        composed.base_dataset.only_dataset = di
        random.seed(a.seed + di); np.random.seed(a.seed + di); torch.manual_seed(a.seed + di)
        # Draw i uses sampler index i: validation samples are seeded by their index (composed_dataset), so a
        # fixed index would return the same sample every time; distinct indices give a fixed, model-independent set.
        cache_path = os.path.join(a.plan_cache, f"{name}.pt") if a.plan_cache else None
        cached = torch.load(cache_path, weights_only=False) if cache_path and os.path.exists(cache_path) else None
        if a.require_plan_cache and cached is None:
            raise SystemExit(f"plan cache missing: {cache_path} (build it on a CPU node first)")
        if cached is not None:
            same = lambda d: {k: v for k, v in d.items() if k != "excluded"}  # noqa: E731
            assert same(cached["protocol"]) == same(meta["protocol"]), f"{cache_path}: protocol differs from this run"
        sample_dir = os.path.join(a.sample_cache, name) if a.sample_cache else None
        if a.dry_run and sample_dir:
            assert cached is not None, "--sample-cache 构建需要已有的 plan cache"
            t1 = time.time()
            n = build_sample_cache(composed, cached["entries"], sample_dir, a)
            print(f"[{name}] sample cache: wrote {n} in {time.time() - t1:.0f}s -> {sample_dir}", flush=True)
            continue
        entries = []
        got, draws, rs = 0, 0, Counter()
        todo = iter(cached["entries"]) if cached is not None else None
        while got < a.per_dataset and draws < a.max_draws * a.per_dataset:
            if todo is not None:
                e = next(todo, None)
                if e is None:
                    break
                draws = e["draw"] + 1
                if e["plan"] is None:
                    rs[e["reason"]] += 1
                    continue
            else:
                draws += 1
            if sample_dir and not a.dry_run:
                path = os.path.join(sample_dir, f"{draws - 1:05d}.pt")
                if not os.path.exists(path):
                    raise SystemExit(f"sample cache missing: {path} (build it on a CPU node first)")
                smp = torch.load(path, weights_only=False)
            else:
                smp = composed[(a.seed * 1_000_000 + draws - 1, a.pool_S, 1.0)]
            ident = (smp["seq_name"], [int(i) for i in smp["ids"]])
            if todo is not None:
                assert ident == (e["seq"], e["ids"]), f"{name} draw {draws - 1}: sample differs from the plan cache"
                plan = unpack_plan(e["plan"])
            else:
                rng = np.random.default_rng(_val_occlusion_seed(smp["seq_name"], smp["ids"]) + a.seed)
                plan, why = build_plan(smp, rng, a.min_target_px, a.min_support)
                entries.append(dict(draw=draws - 1, seq=ident[0], ids=ident[1],
                                    plan=pack_plan(plan) if plan is not None else None, reason=why))
                if plan is None:
                    rs[why] += 1
                    continue
            row = dict(dataset=name, seq=smp["seq_name"], ids=[int(i) for i in smp["ids"]], frame=plan["s"],
                       **{k: plan[k] for k in ("K1", "K2", "removed_B1", "removed_B2", "support", "imbalance",
                                               "stats_B1", "stats_B2", "target_px", "ring_px")})
            if model is not None:
                row.update(run_conditions(model, smp, plan, passes_mask, device))
            rows.append(row)
            got += 1
        sampling[name] = dict(draws=draws, accepted=got, rejected=dict(rs))
        if cache_path and cached is None:
            os.makedirs(a.plan_cache, exist_ok=True)
            torch.save(dict(protocol=meta["protocol"], dataset=name, entries=entries), cache_path + ".tmp")
            os.replace(cache_path + ".tmp", cache_path)
        print(f"[{name}] {got} samples ({draws} drawn, rejected {dict(rs)}) {time.time() - t0:.0f}s", flush=True)
        write_result(a.out + ".partial", meta, sampling, rows)  # 每个数据集后落盘, 超时也不丢已完成部分

    summary = write_result(a.out, meta, sampling, rows)
    if os.path.exists(a.out + ".partial"):
        os.remove(a.out + ".partial")
    s = summary["all"]
    print(json.dumps({k: s.get(k) for k in ("n", "interaction", "balance_B1_minus_B2")}, indent=1)[:4000])


if __name__ == "__main__":
    main()
