"""Completion 外观补全质量: 在验证样本上合成遮挡, 以遮挡前的原图为 GT, 只在遮挡区域内算 PSNR / SSIM / LPIPS。

这是辅助外观补全输出 (comp_rgb = 输入 + M·Δ) 本身的质量, 不是几何恢复性能。
样本: 固定的验证样本 (逐数据集, 验证 pass 的确定性遮挡, 遮挡配置与被测臂无关; 与 cross_view_reliance 同一数据构造),
每样本 --S 帧, 方形 518。样本身份只取决于数据与种子, 各臂、各基线逐帧配对。
区域 (都与 rgb_target_valid 取交, 即原图 RGB 是该表面的有效目标):
  occ     遮挡 M 内全部有效像素;
  recov   M ∧ recovery_mask: 另有输入视角看得到该表面 (completion 训练监督的区域 𝒜);
  unseen  M ∖ recovery_mask: 没有输入视角看得到, 只能单视图猜。
指标: PSNR 用区域内像素的 MSE; SSIM 用全图 SSIM map (高斯窗 11, σ=1.5) 在区域内取均值;
LPIPS 用 AlexNet 的空间 LPIPS map 在区域内取均值。M 外 comp_rgb 等于输入 (= 原图), 不计入。
基线 (--baseline, 无需 checkpoint): input (均值填充的输入本身, 下限参照)、telea (OpenCV 单图修补, 检验是否用到多视角)。

GPU 作业只读 sample cache (现场加载会让 GPU 空闲而被集群回收), 先在 CPU 节点构建:
  python eval/completion_quality.py --build-cache --sample-cache <dir> --out <dir>/build.json
  python eval/completion_quality.py --ckpt <ckpt> --ablation A3 --sample-cache <dir> --out <json>
  python eval/completion_quality.py --baseline telea --sample-cache <dir> --out <json>
(在 training/ 下运行, PYTHONPATH=repo, OCCAM_DATA_ROOT 指向数据)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))]

DATA_ABLATION = "A1"  # 只用于构造验证数据 (遮挡开启); 与被测臂无关
REGIONS = ("occ", "recov", "unseen")
METRICS = ("psnr", "ssim", "lpips")


def regions(smp):
    valid = smp["rgb_target_valid"].bool()
    occ = smp["occlusion_mask"].bool() & valid
    recov = occ & smp["recovery_mask"].bool()
    return {"occ": occ, "recov": recov, "unseen": occ & ~recov}


def ssim_map(x, y, win=11, sigma=1.5):
    """x, y: [N,3,H,W] in [0,1] -> SSIM map [N,H,W] (channel mean)."""
    g = torch.exp(-((torch.arange(win, device=x.device) - win // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    k = (g[:, None] * g[None, :]).expand(3, 1, win, win).contiguous()
    blur = lambda t: F.conv2d(F.pad(t, [win // 2] * 4, mode="reflect"), k, groups=3)  # noqa: E731
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return s.mean(1)


def frame_metrics(pred, gt, reg, lpips_fn, min_px):
    """pred, gt: [S,3,H,W] in [0,1]; reg: {name: [S,H,W] bool}. Returns per-frame dicts (None if too few px)."""
    ss = ssim_map(pred, gt)
    lp = lpips_fn(pred * 2 - 1, gt * 2 - 1)[:, 0]  # [S,H,W]
    se = ((pred - gt) ** 2).mean(1)
    out = []
    for f in range(pred.shape[0]):
        row = {}
        for name, m in reg.items():
            m = m[f]
            n = int(m.sum())
            row[f"{name}_px"] = n
            if n < min_px:
                continue
            mse = float(se[f][m].mean())
            row[f"{name}_psnr"] = 10 * math.log10(1.0 / max(mse, 1e-10))
            row[f"{name}_ssim"] = float(ss[f][m].mean())
            row[f"{name}_lpips"] = float(lp[f][m].mean())
        out.append(row)
    return out


def telea(smp):
    import cv2
    imgs = smp["images"].permute(0, 2, 3, 1).numpy()
    occ = smp["occlusion_mask"].numpy()
    out = []
    for img, m in zip(imgs, occ):
        u8 = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
        out.append(cv2.inpaint(u8, m.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32) / 255)
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2)


def summarize(rows, datasets):
    def stats(vals):
        v = np.array([x for x in vals if x is not None and np.isfinite(x)])
        return dict(n=len(v), mean=float(v.mean()), median=float(np.median(v))) if len(v) else dict(n=0)
    out = {}
    for d in datasets + ["all"]:
        rs = [r for r in rows if d == "all" or r["dataset"] == d]
        out[d] = {f"{g}_{m}": stats([r.get(f"{g}_{m}") for r in rs]) for g in REGIONS for m in METRICS}
    # 数据集均衡: 各数据集均值的均值
    out["balanced"] = {k: float(np.mean([out[d][k]["mean"] for d in datasets if out[d][k]["n"]]))
                       for k in out["all"] if any(out[d][k]["n"] for d in datasets)}
    return out


def cached_sample(smp):
    keys = ("images", "clean_images", "occlusion_mask", "recovery_mask", "rgb_target_valid")
    return dict(seq_name=smp["seq_name"], ids=[int(i) for i in smp["ids"]], **{k: smp[k] for k in keys})


class _Draws(torch.utils.data.Dataset):
    def __init__(self, composed, idx, S):
        self.composed, self.idx, self.S = composed, idx, S

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        return self.idx[j], cached_sample(self.composed[(self.idx[j], self.S, 1.0)])


def build_cache(a):
    """逐数据集按 draw 序号取验证样本, 遮挡有效像素 ≥ min_sample_px 的入选, 直到 --per-dataset 个。"""
    from hydra.utils import instantiate
    from eval.runner import build_cfg
    data_cfg = build_cfg(DATA_ABLATION, overrides=["occlusion_enabled=true"])
    composed = instantiate(data_cfg.data.val, _recursive_=False).dataset
    composed.val_occlusion = True
    names = [type(d).__name__.replace("Dataset", "").lower() for d in composed.base_dataset.datasets]
    index = {}
    for di, name in enumerate(names):
        if a.datasets and name not in a.datasets:
            continue
        composed.base_dataset.only_dataset = di
        out_dir = os.path.join(a.sample_cache, name)
        os.makedirs(out_dir, exist_ok=True)
        got, tried, t0 = [], 0, time.time()
        while len(got) < a.per_dataset and tried < a.max_draws * a.per_dataset:
            batch = list(range(a.seed * 1_000_000 + tried, a.seed * 1_000_000 + tried + a.per_dataset))
            tried += len(batch)
            loader = torch.utils.data.DataLoader(_Draws(composed, batch, a.S), batch_size=None, num_workers=a.workers)
            for draw, smp in loader:
                if len(got) >= a.per_dataset:
                    break
                n = int(regions(smp)["occ"].sum())
                if n < a.min_sample_px:
                    continue
                path = os.path.join(out_dir, f"{draw:07d}.pt")
                torch.save(smp, path + ".tmp")
                os.replace(path + ".tmp", path)
                got.append(draw)
        index[name] = dict(draws=sorted(got), tried=tried)
        print(f"[{name}] {len(got)} samples ({tried} drawn) {time.time() - t0:.0f}s", flush=True)
    meta = dict(S=a.S, seed=a.seed, per_dataset=a.per_dataset, min_sample_px=a.min_sample_px,
                data_ablation=DATA_ABLATION, index=index)
    json.dump(meta, open(os.path.join(a.sample_cache, "index.json"), "w"), indent=1)
    json.dump(meta, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt")
    ap.add_argument("--ablation")
    ap.add_argument("--baseline", choices=["input", "telea"])
    ap.add_argument("--sample-cache", required=True)
    ap.add_argument("--build-cache", action="store_true", help="在 CPU 节点构建 sample cache (不推理)")
    ap.add_argument("--per-dataset", type=int, default=30)
    ap.add_argument("--max-draws", type=int, default=3, help="每个数据集最多取 per_dataset × max_draws 个 draw")
    ap.add_argument("--S", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-sample-px", type=int, default=2000, help="入选样本的遮挡有效像素下限 (全部帧合计)")
    ap.add_argument("--min-px", type=int, default=100, help="逐帧逐区域计指标的像素下限")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--datasets", nargs="*", help="只构建这些数据集 (默认全部; 冒烟用)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch.distributed as dist
    if not dist.is_initialized():  # 数据加载器的 DistributedSampler 需要进程组; 单进程即可
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        if "MASTER_PORT" not in os.environ:
            import socket
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                os.environ["MASTER_PORT"] = str(sock.getsockname()[1])
        dist.init_process_group("gloo", rank=0, world_size=1)
    if a.build_cache:
        from train_utils.data_roots import apply_fast_data_roots
        print(f"[data] fast copies: {apply_fast_data_roots()}", flush=True)
        return build_cache(a)

    assert (a.ckpt and a.ablation) or a.baseline, "--ckpt 与 --ablation 必填 (或用 --baseline)"
    import lpips
    meta = json.load(open(os.path.join(a.sample_cache, "index.json")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_fn = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()
    model = passes_mask = None
    if a.ckpt:
        from eval.runner import load_for_eval
        wrapped, _, passes_mask = load_for_eval(a.ckpt, a.ablation, device=device)
        model = wrapped.model.eval()
        assert getattr(model, "completion_head", None) is not None, f"{a.ablation}: 没有 completion head"
    rows, t0 = [], time.time()
    for name, ent in meta["index"].items():
        for draw in ent["draws"]:
            smp = torch.load(os.path.join(a.sample_cache, name, f"{draw:07d}.pt"), weights_only=False)
            reg = {k: v.to(device) for k, v in regions(smp).items()}
            gt = smp["clean_images"].to(device)
            if model is not None:
                pm = smp["occlusion_mask"].float()[None, :, None].to(device) if passes_mask else None
                with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    pred = model(images=smp["images"][None].to(device), pixel_mask=pm)
                assert "comp_rgb" in pred, "completion head 没有输出 comp_rgb (检查 pixel_mask 是否传入)"
                out = pred["comp_rgb"][0].float().clamp(0, 1).permute(0, 3, 1, 2)
                del pred
            elif a.baseline == "telea":
                out = telea(smp).to(device)
            else:
                out = smp["images"].to(device)
            with torch.no_grad():
                fm = frame_metrics(out, gt, reg, lpips_fn, a.min_px)
            for f, r in enumerate(fm):
                rows.append(dict(dataset=name, seq=smp["seq_name"], draw=draw, frame=f, **r))
        print(f"[{name}] {len(ent['draws'])} samples {time.time() - t0:.0f}s", flush=True)
    summary = summarize(rows, list(meta["index"]))
    res = dict(ckpt=a.ckpt, ablation=a.ablation, baseline=a.baseline, passes_mask=passes_mask,
               protocol={k: meta[k] for k in ("S", "seed", "per_dataset", "min_sample_px", "data_ablation")},
               min_px=a.min_px, sample_cache=a.sample_cache, summary=summary, rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out + ".tmp", "w"))
    os.replace(a.out + ".tmp", a.out)
    b = summary["balanced"]
    print(json.dumps({k: round(v, 4) for k, v in b.items()}, indent=1))


if __name__ == "__main__":
    main()
