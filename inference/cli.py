"""OCCAM 推理 CLI: `infer` (跑前馈出 npz) / `view` (读 npz 起 viser) /
`bonn` (Bonn v2 评估视频两臂 masked 展示: GT 对齐深度/误差图 + 对齐点云 + GT 背景点云)。

**import 纪律 (会静默弄坏 viewer 的那种)**: 本文件顶层只许 import 标准库。
view 子命令跑在 occam_viser env 里, 那里没有 torch / hydra / vggt; infer 侧的所有东西
一律在 _cmd_infer 内部惰性 import。不要把 import 上移。

用法 (从 repo root):
  # 推理 (vggt env, 单卡)
  ~/anaconda3/envs/vggt/bin/python -m inference.cli infer \
      --ckpt training/logs/A3_p2/ckpts/checkpoint_final_ep10.pt --ablation A3 \
      --images-dir X/rgb --masks-dir X/mask --name mine --out-dir tmp/inference_out
  # 数据源 (SAM 输出 / 自己拍的序列 / 数据集导出): 图像与 mask 双目录逐位配对

  # 看图 (viewer env, 无需 GPU; 多个 cloud.npz 进同一场景, 用 Arm 下拉切换)
  python -m inference.cli view \
      tmp/inference_out/mine__A0_ft__*/cloud.npz \
      tmp/inference_out/mine__A3__*/cloud.npz --port 8080

  # Bonn v2 (可选内部模块存在时启用): 单臂 + 输入条件; 复用冻结输入/缓存与 eval 口径
  python -m inference.cli bonn \
      --tier 16 --arm stock --condition dyn_mean --out-dir output/bonn/v2/viz
  python -m inference.cli bonn --list        # 视频/指标/条件可用性
  # 交互点云 (viewer env): input/geo/head/hybrid/source 着色切换, 几何不变;
  # Bonn v2 run 同目录有 gt_cloud.npz 时可在 GUI 勾选 Show GT background / GT only
  python -m inference.cli view \
      output/bonn/v2/viz/n16/<digest8>/<seq>/<arm>/<condition>/<run_id>/cloud.npz --port 8080

输出布局: 一次运行 = 一个自描述目录, 目录名拼参数, 所以换参数重跑不会覆盖旧结果。

  <out-dir>/<seq>__<tag>__fill-<fill>__n<帧数>__dil<膨胀>[__r<起>-<止>]/
      cloud.npz          点云 (全量点 + per-point conf/occ_flag/frame_idx + 相机)
      panel.jpg          横向对比拼图 (最多 --panel-rows 行)
      manifest.json      全部参数 + 逐帧遮挡率 + git rev
      frames/
          clean/f00007.png     原图 (crop 后)
          masked/f00007.png    填充后的模型输入
          comp_rgb/f00007.png  CompletionHead 输出 (仅 A3/A4/A6)
          depth/f00007.png     深度着色图
          occ_mask/f00007.png  实际用的遮挡 mask (已膨胀), 单通道

  frames/ 里是 panel 每一格的可单独查阅版本: 逐像素与 panel 对应格相同, 但存**全部**帧
  (panel 只放 --panel-rows 行), PNG 无损。文件名是**源序列帧号** (f00007 ↔ 源目录中排序后
  的第 7 帧), 不是 0..S-1 的下标。
"""

import argparse
import json
import os
import subprocess
import sys
import time


def _parse_range(s):
    if s is None:
        return None
    assert ":" in s, f"--frame-range 需要 'a:b' 形式, 收到 {s!r}"
    a, b = s.split(":", 1)
    return (int(a) if a.strip() else 0, int(b) if b.strip() else None)


def _git_rev():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _build_parser():
    p = argparse.ArgumentParser(
        prog="inference.cli", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("infer", help="跑前馈, 出 npz + panel + manifest")
    i.add_argument("--ckpt", required=True, help="ckpt 路径 (不支持 'random')")
    i.add_argument("--ablation", required=True,
                   help="必须与该 ckpt 实际训练的臂一致 (A3 / A0_ft / A6 / ...); "
                        "会与 state_dict 交叉校验, 不一致直接报错")
    i.add_argument("--config", default="default")
    i.add_argument("--overrides", nargs="*", default=[])
    # 数据源: 图像与 mask 双目录逐位配对; --raw 只读图像, 不读 mask、不填充
    i.add_argument("--images-dir", required=True)
    i.add_argument("--masks-dir", default=None,
                   help="mask 目录; --raw 时可省略")
    i.add_argument("--raw", action="store_true",
                   help="raw RGB: 只读图像, 不读 mask、不填充; --masks-dir/--dilate/"
                        "--fill 不参与")
    i.add_argument("--name", help="输出名 (默认取 images-dir 的目录名)")
    # 输入侧
    i.add_argument("--num-frames", type=int, default=16)
    i.add_argument("--frame-range", default=None, help="'a:b', 含端点; 默认全序列")
    i.add_argument("--dilate", type=int, default=5,
                   help="mask 膨胀半径, 单位是**原分辨率**像素 (先膨胀后缩放)")
    i.add_argument("--mask-ids", nargs="*", type=int, default=None,
                   help="只把这些 mask 取值当遮挡物; 默认所有非零")
    i.add_argument("--fill", choices=sorted(("mean", "black", "white")), default="mean",
                   help="遮挡区填充色。mean = ImageNet 均值, 训练时唯一见过的填充; "
                        "black / white 是 Issue #47 探针, 属分布外输入")
    i.add_argument("--fill-rgb", nargs=3, type=float, default=None,
                   metavar=("R", "G", "B"),
                   help="自定义填充 RGB, [0,1] 空间; 给了就覆盖 --fill")
    # 前馈 / 输出
    i.add_argument("--device", default="cuda")
    i.add_argument("--amp", choices=["bf16", "off"], default="bf16",
                   help="前馈 dtype (fp16 已禁用, 只用 bf16)")
    i.add_argument("--out-dir", required=True)
    i.add_argument("--tag", default=None,
                   help="运行目录名里的臂字段, 默认用 --ablation。用它区分同一 ablation "
                        "配置下的不同 ckpt (如官方权重用 --tag A0stock)")
    i.add_argument("--no-normalize", action="store_true",
                   help="不做鲁棒归一化, 存模型原始尺度 (两臂并排会一大一小)")
    i.add_argument("--geo", action="store_true",
                   help="用预测深度/相机做跨帧几何取色, 输出 rgb_geo / rgb_geo_blend / "
                        "geo_valid / geo_source 等点云着色与 panel_appearance.jpg")
    i.add_argument("--no-geo-blend", action="store_true",
                   help="有 --geo 时跳过局部颜色校正/接缝修饰, 只输出原始 geo")
    i.add_argument("--geo-abs-tol", type=float, default=0.02,
                   help="geo 深度一致性绝对容差 (模型尺度)")
    i.add_argument("--geo-rel-tol", type=float, default=0.05,
                   help="geo 深度一致性相对容差")
    i.add_argument("--blend-ring", type=int, default=8,
                   help="geo_blend 背景环半径 (模型分辨率像素)")
    i.add_argument("--blend-smooth", type=int, default=3,
                   help="geo_blend 校正量平滑半径; 0 = 不平滑")
    i.add_argument("--blend-min-pairs", type=int, default=64,
                   help="geo_blend 每个来源帧估计 gain/bias 的最少背景像素")
    i.add_argument("--panel-rows", type=int, default=8)

    v = sub.add_parser("view", help="读 npz 起 viser (不需要 torch / GPU)")
    v.add_argument("npz", nargs="+")
    v.add_argument("--port", type=int, default=8080)
    v.add_argument("--host", default="0.0.0.0")
    v.add_argument("--point-size", type=float, default=0.002)
    v.add_argument("--selftest", action="store_true",
                   help="把每个控件分支翻一遍后退出, 不起服务 (验 npz 可视化通路)")
    v.add_argument("--no-shared-scale", action="store_true",
                   help="关闭同场景跨 arm 共用显示尺度; 默认每个 scene 以第一个 npz 为参考")

    _here = os.path.dirname(os.path.abspath(__file__))
    if os.path.isfile(os.path.join(_here, "bonn_window.py")):
        b = sub.add_parser("bonn", help="Bonn v2 单臂+输入条件展示 (深度/GT/误差、跨帧 geo 取色、"
                                        "completion head 合成与点云); 口径细节见 bonn_window.py")
        b.add_argument("--sequence", default=None,
                       help="视频名; 缺省按 stock/A2 的 masked:R.abs_rel 差值中位数规则自动选, "
                            "选定后所有条件与 arm 都在该视频上展示")
        b.add_argument("--tier", type=int, choices=(10, 16, 24), default=16,
                       help="windows_v2 冻结档位 (默认 16); 模型输入是该档全部帧")
        b.add_argument("--list", action="store_true",
                       help="列出该档视频、两臂指标与各 arm 的条件可用性后退出")
        b.add_argument("--manifest", default="training/eval/bonn/windows_v2.json")
        b.add_argument("--cache-dir", default="output/bonn/v2/cache")
        b.add_argument("--results-dir", default=None,
                       help="结果根目录; 缺省 output/bonn/v2/results, 按档位取 n<tier>/")
        b.add_argument("--root", default=None, help="Bonn 数据根 (默认同 bonn_io.DEFAULT_ROOT)")
        b.add_argument("--arm",
                       choices=["stock", "A0ft", "A1", "A2", "A3nb", "A5ab", "A3nbl15", "A3nbl015"],
                       default="stock",
                       help="结果标签/默认 checkpoint (stock / A0ft / A1 / A2 / A3nb / "
                            "A5ab / A3nbl15 / A3nbl015)")
        b.add_argument("--allow-missing-reference", action="store_true",
                       help="允许该 arm 的正式结果缺失: 仍生成展示 run, 但 metric_check 标为 "
                            "not_available, 不登记为 benchmark; 默认严格检查")
        b.add_argument("--arm-tag", default=None, help="覆盖结果标签 (默认同 --arm)")
        b.add_argument("--ckpt", default=None, help="覆盖 checkpoint (默认取 arm 预设)")
        b.add_argument("--ablation", default=None, help="覆盖 ablation (默认取 arm 预设)")
        b.add_argument("--condition", choices=["raw", "dyn_mean", "dyn_white", "dyn_black",
                                               "box_mean", "box_white", "box_black"],
                       default="dyn_mean", help="输入条件 (填充 mask × 填充色)")
        b.add_argument("--reuse-cache", choices=["auto", "off"], default="auto",
                       help="auto: 优先复用同视频/档位/arm/条件的预测缓存; off: 总是重新前馈")
        b.add_argument("--no-geo", action="store_true", help="跳过跨帧取色 (只出 input/head)")
        b.add_argument("--geo-abs-tol", type=float, default=0.02,
                       help="深度一致性绝对容差 (模型尺度)")
        b.add_argument("--geo-rel-tol", type=float, default=0.05,
                       help="深度一致性相对容差")
        b.add_argument("--no-geo-blend", action="store_true",
                       help="跳过局部颜色校正/接缝修饰 (只输出原始 geo)")
        b.add_argument("--blend-ring", type=int, default=8,
                       help="目标 mask 外用于估计颜色校正的背景环半径 (模型分辨率像素)")
        b.add_argument("--blend-smooth", type=int, default=3,
                       help="校正量窄范围平滑半径; 0 = 不平滑")
        b.add_argument("--blend-min-pairs", type=int, default=64,
                       help="每个来源帧估计 gain/bias 所需的最少背景对应像素")
        b.add_argument("--config", default="default")
        b.add_argument("--overrides", nargs="*", default=[])
        b.add_argument("--device", default="cuda")
        b.add_argument("--amp", choices=["bf16", "off"], default="bf16",
                       help="前馈 dtype (默认 bf16); fp16 已禁用")
        b.add_argument("--panel-rows", type=int, default=8,
                       help="panel 行数 (未给 --panel-frames 时均匀抽帧)")
        b.add_argument("--panel-frames", nargs="*", type=int, default=None,
                       help="panel 展示行的**下标** (0..S-1); 只影响展示, 不改变模型输入")
        # 旧参数: 保留解析以便给出迁移提示, 不参与运行
        b.add_argument("--window", default=None, help=argparse.SUPPRESS)
        b.add_argument("--frames", nargs="*", type=int, default=None, help=argparse.SUPPRESS)
        b.add_argument("--results-stock", default=None, help=argparse.SUPPRESS)
        b.add_argument("--results-a2", default=None, help=argparse.SUPPRESS)
        b.add_argument("--arm-a-ckpt", default=None, help=argparse.SUPPRESS)
        b.add_argument("--arm-a-ablation", default=None, help=argparse.SUPPRESS)
        b.add_argument("--arm-a-tag", default=None, help=argparse.SUPPRESS)
        b.add_argument("--arm-b-ckpt", default=None, help=argparse.SUPPRESS)
        b.add_argument("--arm-b-ablation", default=None, help=argparse.SUPPRESS)
        b.add_argument("--arm-b-tag", default=None, help=argparse.SUPPRESS)
        b.add_argument("--out-dir", default="output/bonn/v2/viz")

    if os.path.isfile(os.path.join(_here, "davis_visualization.py")):
        d = sub.add_parser("davis", help="DAVIS2016 mask 边界可视化 (prepare/infer/compare/view/index); "
                                         "参数直接透传, 见 inference/davis_visualization.py")
        d.add_argument("davis_args", nargs=argparse.REMAINDER)
    return p


def _run_dirname(name, tag, fill_name, num_frames, dilate, frame_range):
    """一次运行 = 一个自描述目录名。参数拼进目录名, 所以不同参数的运行不会互相覆盖,
    也不必翻 manifest 才知道某个目录是什么条件跑的。

    分隔符用 '__' 而不是单下划线/连字符: 序列名本身常含 '-' (breakdance-flare),
    tag 里也可能有 '_' (A0stock_black), 双下划线保证字段边界不含糊。
    """
    parts = [name, tag, f"fill-{fill_name}", f"n{num_frames}", f"dil{dilate}"]
    if frame_range is not None:
        lo, hi = frame_range
        parts.append(f"r{lo}-{'end' if hi is None else hi}")
    return "__".join(str(p) for p in parts)


def _resolve_sources(args, sequence):
    name = args.name or os.path.basename(os.path.abspath(args.images_dir.rstrip("/")))
    return [(name, args.images_dir, args.masks_dir)]


def _cmd_infer(args):
    # 惰性 import: 见文件顶部 import 纪律
    from inference import panel, pointcloud, raw_sequence, sequence
    from inference.predictor import OccamPredictor

    sources = _resolve_sources(args, sequence)
    os.makedirs(args.out_dir, exist_ok=True)
    frame_range = _parse_range(args.frame_range)

    if args.raw:
        if args.masks_dir or args.fill_rgb is not None:
            print("[infer] raw: 忽略 --masks-dir / --fill-rgb, 不读 mask、不填充")
        fill_rgb, fill_name = (0.0, 0.0, 0.0), "none"
    elif args.fill_rgb is not None:
        fill_rgb, fill_name = tuple(args.fill_rgb), "custom"
    else:
        fill_rgb, fill_name = sequence.FILL_PRESETS[args.fill], args.fill
    # tag 不再追加填充名: 填充已经进了运行目录名 (_run_dirname), 再加就重复了
    tag = args.tag or args.ablation

    t0 = time.time()
    pred = OccamPredictor(args.ckpt, args.ablation, config=args.config,
                          overrides=args.overrides, device=args.device, amp=args.amp)
    print(f"[infer] 模型就绪 {time.time() - t0:.1f}s  臂标志={pred.arm_flags}")

    for name, img_dir, mask_dir in sources:
        t1 = time.time()
        if args.raw:
            seq = raw_sequence.load_raw_sequence(
                name, img_dir, num_frames=args.num_frames, frame_range=frame_range)
        else:
            assert mask_dir, f"{name}: 非 raw 推理需要 --masks-dir"
            seq = sequence.load_sequence(
                name, img_dir, mask_dir, num_frames=args.num_frames,
                frame_range=frame_range, dilate_px=args.dilate, mask_ids=args.mask_ids,
                mean_fill=fill_rgb)
        cov = seq.coverage_per_frame
        if args.raw:
            assert max(cov) == 0.0, f"{name}: raw 序列不应该有 mask"
        else:
            assert max(cov) > 0, (
                f"{name}: 所有帧的 mask 都是空的 —— 检查 masks_dir 与二值化口径 "
                f"({mask_dir})")
        print(f"[infer] {name}: {len(seq.frame_idx)} 帧 {tuple(seq.images.shape[-2:])} "
              f"源 {seq.src_hw}  遮挡率 min/mean/max = "
              f"{min(cov):.3f}/{sum(cov) / len(cov):.3f}/{max(cov):.3f}")

        preds = pred(seq.masked_images, seq.occ_mask)
        extra, appearance, app_cols = None, None, None
        if args.geo:
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
            from inference import geo_color
            depth_np = preds["depth"].float()[0, ..., 0].cpu().numpy()
            conf_np = preds["depth_conf"].float()[0].cpu().numpy()
            extri_t, intri_t = pose_encoding_to_extri_intri(
                preds["pose_enc"].float().cpu(), depth_np.shape[-2:])
            appearance = geo_color.cloud_color_fields(
                depth_np, extri_t[0].numpy(), intri_t[0].numpy(),
                seq.masked_images.permute(0, 2, 3, 1).numpy(), seq.occ_mask.numpy(),
                depth_conf=conf_np, abs_tol=args.geo_abs_tol, rel_tol=args.geo_rel_tol,
                blend=not args.no_geo_blend, ring_radius=args.blend_ring,
                smooth_radius=args.blend_smooth, min_pairs=args.blend_min_pairs)
            extra = appearance["extra"]
        cloud = pointcloud.build_pointcloud(preds, seq, normalize=not args.no_normalize,
                                            extra_pixel_fields=extra)

        run_dir = os.path.join(args.out_dir, _run_dirname(
            name, tag, fill_name, len(seq.frame_idx), seq.dilate_px, frame_range))
        os.makedirs(run_dir, exist_ok=True)
        pointcloud.save_npz(os.path.join(run_dir, "cloud.npz"), cloud)
        cols = panel.save_panel(os.path.join(run_dir, "panel.jpg"), seq, preds,
                                args.panel_rows)
        components = panel.save_components(os.path.join(run_dir, "frames"), seq, preds)
        if appearance is not None:
            app_cols = panel.save_appearance_panel(
                os.path.join(run_dir, "panel_appearance.jpg"), seq,
                appearance["layers"], appearance["source"],
                appearance["extra"]["geo_valid"], args.panel_rows)
        manifest = {
            "name": name,
            "tag": tag,
            "ckpt": os.path.abspath(args.ckpt),
            "ablation": args.ablation,
            "arm_flags": pred.arm_flags,
            "ckpt_info": pred.ckpt_info,
            "images_dir": os.path.abspath(img_dir),
            "masks_dir": None if args.raw else os.path.abspath(mask_dir),
            "raw": bool(args.raw),
            "frame_idx": seq.frame_idx,
            "num_frames": len(seq.frame_idx),
            "frame_range": args.frame_range,
            "dilate_px_at_source": seq.dilate_px,
            "mask_ids": None if args.raw else args.mask_ids,
            "fill": fill_name,
            "fill_rgb": None if args.raw else list(seq.fill_rgb),
            "fill_in_training_distribution": (not args.raw and fill_name == "mean"),
            "src_hw": list(seq.src_hw),
            "model_hw": [int(seq.images.shape[-2]), int(seq.images.shape[-1])],
            "coverage_per_frame": [round(c, 5) for c in cov],
            "amp": args.amp,
            "panel_columns": cols,
            "frames_dir_channels": components,
            "appearance": None if appearance is None else {
                "layers": list(appearance["layers"]),
                "panel": "panel_appearance.jpg",
                "panel_columns": app_cols,
                "stats": appearance["stats"],
                "note": "post-hoc cross-view color from predicted geometry; "
                        "does not change depth/pose; no GT used",
            },
            "cloud": cloud["_meta"],
            "git_rev": _git_rev(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.time() - t1, 1),
        }
        with open(os.path.join(run_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"[infer] {name}: {cloud['_meta']['n_points']} 点 -> {run_dir}/")
        print(f"[infer]   cloud.npz | panel.jpg ({cols})"
              f"{' | panel_appearance.jpg (' + app_cols + ')' if app_cols else ''}"
              f" | manifest.json | frames/{{{','.join(components)}}} 各 "
              f"{len(seq.frame_idx)} 张 PNG  {time.time() - t1:.1f}s")


def _cmd_view(args):
    from inference.viewer import serve

    serve(args.npz, port=args.port, point_size=args.point_size, host=args.host,
          selftest=args.selftest, shared_scale=not args.no_shared_scale)


def _cmd_bonn(args):
    from inference.bonn_window import cmd_bonn

    cmd_bonn(args)


def _cmd_davis(args):
    from inference.davis_visualization import main as davis_main

    davis_main(args.davis_args)


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.cmd == "infer":
        _cmd_infer(args)
    elif args.cmd == "bonn":
        _cmd_bonn(args)
    elif args.cmd == "davis":
        _cmd_davis(args)
    else:
        _cmd_view(args)


if __name__ == "__main__":
    sys.exit(main())
