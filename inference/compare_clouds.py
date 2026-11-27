"""比较两份(或多份)点云: sim3 对齐后分区报残差。

**为什么必须先对齐。** VGGT 的预测只到相似变换那一级 —— 同一场景输出成 1.00 还是 1.03 个
单位宽都不算错, 因为没有任何东西给它绝对尺度。这个「整体缩放/旋转/平移可任意而不算错」的
自由度叫 gauge。两份云直接相减, 量到的是 gauge 差异 + 真实几何差异的混合物, 而 gauge 项
随离原点距离线性放大, 于是**远处的点差异看着大、近处的看着小**, 与几何好坏无关。

实测过这个陷阱有多真: 同一 ckpt 同一序列, 只把遮挡区填充色从 mean 换成 black, 整个场景的
尺度就差了 3%; 直接相减得到「遮挡区差异 0.0095 / 非遮挡区 0.0201」, 读起来像是"差异主要在
背景", 而对齐之后是「遮挡区 0.0103 / 非遮挡区 0.0021」—— 结论完全相反。

**做法。** 只用**非遮挡区的高-conf 点**解一个最优 sim3(Umeyama), 把 B 套到 A 上。非遮挡区
是两次都未被改动的区域, 理应一致, 所以它是可信的对齐依据; 用它拟合等于把 gauge 钉死在
"背景一致"这个规范上。套准后剩下的残差就是真实几何差异。

**怎么读结果。** 看 `遮挡区/非遮挡区` 的比值:
  ≈1  两份云在遮挡区没有系统差异(该条件对那块几何没影响)
  >>1 差异局部集中在遮挡区 —— 模型在"重建填充块"而不是忽略它 (Issue #47 的失败模式)

torch-free, 只依赖 numpy, 所以 vggt 与 occam_viser 两个 env 都能跑。

用法 (从 repo root; 第一个参数是参照, 其余逐个与它比):
  python -m inference.compare_clouds \
      out/<seq>__A0stock__fill-mean__.../cloud.npz \
      out/<seq>__A0stock__fill-black__.../cloud.npz \
      out/<seq>__A0stock__fill-white__.../cloud.npz
"""

import argparse
import json
import os

import numpy as np

# 拟合只用 conf 高于此分位的非遮挡点: 低 conf 点(天空/无纹理区)本身抖, 会污染 sim3。
DEFAULT_FIT_CONF_PERCENTILE = 70.0
DEFAULT_MAX_FIT_POINTS = 60000


def load_cloud(path: str) -> dict:
    """读 cloud.npz 并**反归一化回模型原始尺度**。

    infer 导出时为了两份云视觉可比做过 (xyz - center)/scale, 那是显示用的;比几何必须先撤掉,
    否则等于先各自套了一个不同的 gauge 再来比 gauge。
    """
    z = np.load(path)
    center = z["norm_center"].astype(np.float64)
    scale = float(z["norm_scale"])
    return {
        "path": path,
        "name": _display_name(path),
        "xyz": z["xyz"].astype(np.float64) * scale + center,
        "conf": z["conf"],
        "occ": z["occ_flag"].astype(bool),
        "frame_idx": z["frame_idx"],
        "hw": tuple(int(v) for v in z["hw"]),
        "norm_scale": scale,
    }


def _display_name(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem in ("cloud", "pointcloud", "points"):
        return os.path.basename(os.path.dirname(os.path.abspath(path))) or stem
    return stem


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple:
    """求 (s, R, t) 使 s·R·src + t 最接近 dst (最小二乘)。Umeyama 1991。

    src/dst: [N,3] 一一对应。返回 s float, R [3,3], t [3]。
    """
    assert src.shape == dst.shape and src.ndim == 2 and src.shape[1] == 3
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    sigma = dc.T @ sc / n
    U, D, Vt = np.linalg.svd(sigma)
    # 防反射: det(R) 必须为 +1, 否则把最小奇异值那一维翻回来
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = (sc ** 2).sum() / n
    s = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 0 else 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def _check_comparable(ref: dict, other: dict) -> list:
    """逐点比较要求两份云点序一致。返回告警列表, 硬性不一致直接抛。"""
    warns = []
    assert ref["xyz"].shape == other["xyz"].shape, (
        f"点数不同 ({ref['xyz'].shape[0]} vs {other['xyz'].shape[0]}), 无法逐点比较。"
        " 两份云必须同序列、同抽帧、同分辨率(通常意味着只有被比较的那一个参数不同)"
    )
    assert ref["hw"] == other["hw"], f"分辨率不同 {ref['hw']} vs {other['hw']}"
    assert np.array_equal(ref["frame_idx"], other["frame_idx"]), \
        "抽帧不同, 逐点对应关系不成立 —— 检查 --num-frames / --frame-range 是否一致"
    if not np.array_equal(ref["occ"], other["occ"]):
        n = int((ref["occ"] != other["occ"]).sum())
        warns.append(f"遮挡 mask 不同 ({n} 个点归属不一致, 通常是 --dilate 不同); "
                     "分区一律按参照那份的 occ_flag 算")
    return warns


def compare(ref: dict, other: dict, fit_conf_percentile=DEFAULT_FIT_CONF_PERCENTILE,
            max_fit_points=DEFAULT_MAX_FIT_POINTS, seed=0) -> dict:
    warns = _check_comparable(ref, other)
    occ = ref["occ"]

    # 拟合点: 非遮挡 且 conf 高 (两份都高, 免得挑到只有一边可信的点)
    thr_r = np.percentile(ref["conf"], fit_conf_percentile)
    thr_o = np.percentile(other["conf"], fit_conf_percentile)
    pool = np.flatnonzero((~occ) & (ref["conf"] >= thr_r) & (other["conf"] >= thr_o))
    assert pool.size >= 100, (
        f"可用于对齐的非遮挡高-conf 点只有 {pool.size} 个, 太少。"
        " 试着降低 --fit-conf-percentile"
    )
    idx = pool
    if pool.size > max_fit_points:
        idx = np.random.default_rng(seed).choice(pool, max_fit_points, replace=False)

    s, R, t = umeyama_sim3(other["xyz"][idx], ref["xyz"][idx])
    aligned = s * (other["xyz"] @ R.T) + t
    resid = np.linalg.norm(aligned - ref["xyz"], axis=1)

    # 用参照的场景尺度把残差换成"占场景多大比例", 免得读者要自己脑补量纲
    denom = ref["norm_scale"] if ref["norm_scale"] > 0 else 1.0
    rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))

    def stats(m):
        r = resid[m]
        return {
            "n": int(m.sum()),
            "median": float(np.median(r)) if r.size else float("nan"),
            "mean": float(r.mean()) if r.size else float("nan"),
            "p90": float(np.percentile(r, 90)) if r.size else float("nan"),
            "median_pct_of_scene": float(100 * np.median(r) / denom) if r.size else float("nan"),
        }

    occ_st, free_st = stats(occ), stats(~occ)
    # 退化判据用**相对场景尺度**的阈值, 不是 >0: 自比时两边残差都是 1e-16 量级,
    # 它们的比值是 0/0 噪声, 报出来会被误读成真实结论。
    degenerate = not (np.isfinite(free_st["median"]) and free_st["median"] > 1e-6 * denom)
    ratio = float("nan") if degenerate else occ_st["median"] / free_st["median"]
    if degenerate:
        warns.append("非遮挡区残差已在数值噪声量级(两份云几何几乎逐点相同), "
                     "比值无意义故不报")
    return {
        "ref": ref["name"],
        "other": other["name"],
        "sim3": {"scale": s, "rotation_deg": rot_deg,
                 "translation_norm": float(np.linalg.norm(t)),
                 "n_fit_points": int(idx.size),
                 "fit_conf_percentile": fit_conf_percentile},
        "occluded": occ_st,
        "non_occluded": free_st,
        "occ_over_free_median_ratio": ratio,
        "warnings": warns,
    }


def _print_report(results: list) -> None:
    for r in results:
        for w in r["warnings"]:
            print(f"  warn: {w}")
    print()
    print(f"{'对比 (参照 = ' + results[0]['ref'] + ')':<44} "
          f"{'拟合尺度':>9} {'旋转°':>7} {'非遮挡区':>10} {'遮挡区':>10} {'比值':>7}")
    print("-" * 92)
    for r in results:
        ratio = r["occ_over_free_median_ratio"]
        rs = "     —" if not np.isfinite(ratio) else f"{ratio:>6.2f}x"
        print(f"{r['other']:<44} {r['sim3']['scale']:>9.4f} "
              f"{r['sim3']['rotation_deg']:>7.3f} "
              f"{r['non_occluded']['median']:>10.5f} {r['occluded']['median']:>10.5f} "
              f"{rs}")
    print("-" * 92)
    print("残差 = sim3 对齐后的逐点 L2 中位数(模型原始尺度)。占场景尺度比例:")
    for r in results:
        print(f"  {r['other']:<42} 非遮挡 {r['non_occluded']['median_pct_of_scene']:.2f}% | "
              f"遮挡 {r['occluded']['median_pct_of_scene']:.2f}%")
    print()
    print("比值 ≈1 ⇒ 遮挡区无系统差异; >>1 ⇒ 差异局部集中在遮挡区。")


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npz", nargs="+", help="第一个是参照, 其余逐个与它比")
    p.add_argument("--fit-conf-percentile", type=float,
                   default=DEFAULT_FIT_CONF_PERCENTILE,
                   help="对齐只用 conf 高于此分位的非遮挡点")
    p.add_argument("--max-fit-points", type=int, default=DEFAULT_MAX_FIT_POINTS)
    p.add_argument("--seed", type=int, default=0, help="拟合点抽样种子")
    p.add_argument("--json", default=None, help="结果 JSON 输出路径")
    args = p.parse_args(argv)
    assert len(args.npz) >= 2, "至少要两份点云"

    ref = load_cloud(args.npz[0])
    results = [compare(ref, load_cloud(pth), args.fit_conf_percentile,
                       args.max_fit_points, args.seed) for pth in args.npz[1:]]
    _print_report(results)
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"reference": args.npz[0], "comparisons": results}, f,
                      indent=2, ensure_ascii=False)
        print(f"[json] {args.json}")


if __name__ == "__main__":
    main()
