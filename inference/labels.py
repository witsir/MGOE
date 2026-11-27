"""点云运行目录的显示标签 (stdlib only, viewer 在 occam_viser env 里也能用)。

优先级: 同目录 manifest.json 的语义字段 > 目录结构。Bonn v2 运行用
`arm.tag/condition + 视频短名 + 运行时间`; 旧 Bonn 两臂对比标成 `stock-vs-A2 (legacy)`;
`infer` demo 用 name/ablation/fill/帧数。manifest 缺失时才退回目录名, 避免 Arm 下拉
只剩 `run-2026...` 这类无法辨认的选项。
"""

import json
import os
import re

_RUN_RE = re.compile(r"^run-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})")


def run_short(run_dir: str) -> str:
    """run-YYYYmmdd-HHMMSS -> 'MM-DD HH:MM'; 其他目录名原样返回。"""
    m = _RUN_RE.match(os.path.basename(run_dir.rstrip("/")))
    if not m:
        return os.path.basename(run_dir.rstrip("/"))
    _, mo, d, h, mi, _ = m.groups()
    return f"{mo}-{d} {h}:{mi}"


def short_video(name) -> str:
    return str(name).replace("rgbd_bonn_", "") if name else ""


def cloud_label(npz_path: str) -> str:
    """cloud.npz 路径 -> Arm 下拉标签 (不含唯一性后缀)。"""
    run_dir = os.path.dirname(os.path.abspath(npz_path))
    manifest = {}
    path = os.path.join(run_dir, "manifest.json")
    if os.path.isfile(path):
        try:
            with open(path) as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}
    when = run_short(run_dir)

    arm = manifest.get("arm") or {}
    if (arm.get("tag") or arm.get("display")) and manifest.get("condition"):
        bits = [f"{arm.get('display') or arm['tag']}/{manifest['condition']}"]
        vid = short_video(manifest.get("video"))
        if vid:
            bits.append(vid)
        bits.append(when)
        return " · ".join(bits)

    if manifest.get("arms"):
        pair = os.path.basename(os.path.dirname(run_dir)) or "legacy"
        bits = [pair]
        vid = short_video(manifest.get("video"))
        if vid:
            bits.append(vid)
        bits.append(f"legacy {when}")
        return " · ".join(bits)

    if manifest.get("name") or manifest.get("ablation"):
        bits = []
        if manifest.get("name"):
            bits.append(str(manifest["name"]))
        arm_label = manifest.get("tag") or manifest.get("ablation")
        if arm_label:
            bits.append(str(arm_label))
        if manifest.get("fill") not in (None, ""):
            bits.append(f"fill-{manifest['fill']}")
        if manifest.get("num_frames"):
            bits.append(f"n{manifest['num_frames']}")
        return " · ".join(bits) if bits else when

    # 无 manifest: 尽量用目录结构 (arm/condition/run 或 pair/run)
    parts = run_dir.split(os.sep)
    if os.path.basename(run_dir).startswith("run-") and len(parts) >= 3:
        return "/".join(parts[-3:])
    return os.path.basename(run_dir) or os.path.basename(npz_path)
