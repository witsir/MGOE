"""SAM3 视频跟踪: 在序列网格帧上生成排除候选的轨迹 (ProcessData 环境, 不依赖 OCCAM 代码)。

两类对象 (docs/specs/dynamic-benchmark.md):
  文本提示  person / balloon: 每个提示词在首帧加文本提示后双向传播, 检测器持续发现新实例;
  目标实例  箱子类序列中按任务确认的目标 (targets_v1.json): 在目标清晰可见的一帧以框或 mask 指定,
            作为单个跟踪对象双向传播; 跟丢时在 extra_prompts 中于其他帧补提示 (同一对象)。框按 SAM 惯例转为两个角点 (标签 2 / 3) 走实例接口;
            SAM3 的语义框提示会检测所有相似物体, 不用于此。
输入: export-frames 导出的网格清单 (每行 "<序列> <关联帧序号> <rgb 相对路径>"), 原始 (未去畸变) RGB 以 PIL 列表传入。
视频模型内部固定 bf16, 需 A40 / L20 等原生 bf16 卡。超长序列按 --max-chunk 分段 (文本轨迹 id 加段前缀, 跨段不关联);
目标实例所在序列不分段。
输出 <out>/<序列>/<rgb 文件名>.png  uint16 轨迹 id, 0 = 背景; 文本轨迹 = 段*10000 + 提示词序号*1000 + 对象 id,
                                   目标 = 9000 + 目标序号; 重叠像素归目标, 其次归该帧概率最高的文本轨迹
     <out>/<序列>/tracks.json        轨迹 id → {source: text|target, prompt, frames, mean_prob}
     <out>/<序列>/track_map.json     v2: 新轨迹 id → 身份状态 mapped / not_excluded / unmapped / ambiguous;
                                     mapped 带旧 mask 物体编号, 其余不静默当作已确认物体
     <out>/<序列>/meta.json          SAM3 版本、提示、阈值、状态计数、GPU、耗时与显存峰值

--publish 指定只写这些帧的轨迹图 (v2 选中帧); 跟踪仍使用 --lattice 的完整清单 (可含上下文帧),
未发布的帧不写图。--reference-mask-version + --reference-sam3 + --designations 在网格帧上同时对照
旧 mask 物体与旧 SAM3 轨迹, 区分已确认排除 / 明确不排除 / 映射失败 / 歧义。v2 示例 (新跟踪必须写
独立目录, 不能等于 --reference-sam3):
    python training/eval/bonn/sam3_video_masks.py --lattice output/bonn/v2/sam3_video/tracking.txt \\
        --publish output/bonn/v2/sam3_video/publish.txt --reference-mask-version v1 \\
        --reference-sam3 <bonn 根>/derived/sam3_video/v2 \\
        --designations output/bonn/sam3_video/designations.json \\
        --root <bonn 根> --out <bonn 根>/derived/sam3_video/v3 --targets training/eval/bonn/targets_v1.json
"""

import argparse
import json
import os
import subprocess
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

PROMPTS_DEFAULT = ("person", "balloon")
TARGET_ID_BASE = 9000
MAP_MIN = 0.2  # v2: 新轨迹与参考 mask 中某物体的重叠比例低于此值时不认作已确认物体


def _is_target(tid):
    return TARGET_ID_BASE <= tid < TARGET_ID_BASE + 1000


def _old_object_table(designations_seq: dict) -> dict:
    """旧认定中排除轨迹 → 旧 mask 物体编号 (与 instances.object_table 一致)。"""
    ex = designations_seq or {}
    tids = sorted([int(t) for t, d in ex.items() if d.get("excluded")],
                  key=lambda t: (ex[str(t)].get("source") != "target", t))
    return {t: k + 1 for k, t in enumerate(tids)}


def classify_track(new_tid: int, px: int, old_track_overlap: dict, old_obj_overlap: dict,
                   designations_seq: dict, map_min: float) -> dict:
    """把新轨迹映射到旧认定身份。

    status:
      mapped       与旧确认排除轨迹/物体一致
      not_excluded 明确对应旧未排除轨迹, 保持背景
      unmapped     没有参考重叠、低于阈值或缺少旧认定
      ambiguous    同时对应多个身份, 或旧轨迹与旧 mask 物体编号不一致
    """
    des = designations_seq or {}
    obj_table = _old_object_table(des)

    def old_info(tid):
        info = des.get(str(tid))
        if not isinstance(info, dict):
            return None
        if info.get("excluded"):
            obj = obj_table.get(int(tid))
            return ("excluded", obj) if obj else ("unknown", None)
        return ("not_excluded", 0)

    def significant(overlaps):
        return {int(t): c for t, c in overlaps.items() if px and c / px >= map_min}

    def best_obj():
        if not old_obj_overlap:
            return 0, 0
        return max(((int(o), int(c)) for o, c in old_obj_overlap.items() if int(o) > 0),
                   key=lambda kv: kv[1], default=(0, 0))

    if _is_target(new_tid):
        k = new_tid - TARGET_ID_BASE - 1
        old_tid = TARGET_ID_BASE + k + 1
        info = old_info(old_tid)
        if info is None:
            return dict(status="unmapped", object=0, reason=f"目标 {new_tid} 无旧认定轨迹 {old_tid}")
        st, obj = info
        if st == "not_excluded":
            return dict(status="not_excluded", object=0, reason="旧认定明确不排除")
        if st != "excluded" or not obj:
            return dict(status="unmapped", object=0, reason="旧认定缺少目标物体编号")
        bobj, bcnt = best_obj()
        if bcnt and bobj != obj and bcnt / max(px, 1) >= map_min:
            return dict(status="ambiguous", object=0,
                        reason=f"目标与旧 mask 物体 {bobj} 不一致")
        for old, cnt in significant(old_track_overlap).items():
            if old == old_tid:
                continue
            st2, obj2 = old_info(old) or ("unknown", None)
            if st2 == "excluded" and obj2 != obj:
                return dict(status="ambiguous", object=0,
                            reason=f"目标轨迹同时重合旧物体 {obj2}")
            if st2 == "not_excluded":
                return dict(status="ambiguous", object=0,
                            reason=f"目标轨迹重合旧未排除轨迹 {old}")
        return dict(status="mapped", object=int(obj), old_track=old_tid,
                    reason="target identity")

    if not px:
        return dict(status="unmapped", object=0, reason="没有参考帧重叠")
    sig = significant(old_track_overlap)
    if not sig:
        return dict(status="unmapped", object=0, reason="重叠低于 map-min 或无旧轨迹")
    statuses, objs, unknown = set(), set(), []
    for old in sig:
        info = old_info(old)
        if info is None:
            unknown.append(old)
            continue
        st, obj = info
        statuses.add(st)
        if st == "excluded":
            if not obj:
                unknown.append(old)
            else:
                objs.add(obj)
    if unknown:
        return dict(status="unmapped", object=0, reason=f"旧轨迹 {sorted(unknown)} 缺认定")
    if len(statuses) > 1:
        return dict(status="ambiguous", object=0, reason="同时重合排除与未排除旧轨迹")
    if "excluded" in statuses:
        if len(objs) > 1:
            return dict(status="ambiguous", object=0, reason=f"同时重合多个排除物体 {sorted(objs)}")
        obj = next(iter(objs))
        bobj, bcnt = best_obj()
        if bcnt and bobj != obj:
            return dict(status="ambiguous", object=0,
                        reason=f"旧轨迹物体 {obj} 与旧 mask 物体 {bobj} 不一致")
        if bcnt / max(px, 1) < map_min:
            return dict(status="ambiguous", object=0, reason="旧 mask 物体重叠低于 map-min")
        return dict(status="mapped", object=int(obj),
                    old_track=max(sig, key=sig.get), reason="overlaps confirmed excluded track")
    bobj, bcnt = best_obj()
    if bcnt / max(px, 1) >= map_min:
        return dict(status="ambiguous", object=0, reason="未排除轨迹重合旧 mask 物体")
    return dict(status="not_excluded", object=0,
                old_track=max(sig, key=sig.get), reason="overlaps confirmed not-excluded track")


def sam3_commit():
    import sam3
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=os.path.dirname(os.path.dirname(sam3.__file__))).strip()
    except Exception:
        return None


def _collect(predictor, sid, thr, per_frame, id_of, start=None):
    req = dict(type="propagate_in_video", session_id=sid, output_prob_thresh=thr)
    if start is not None:  # 仅实例提示时须显式给起始帧, 否则传播前的语义提示检查会报错
        req["start_frame_index"] = start
    for resp in predictor.handle_stream_request(req):
        out = resp["outputs"]
        probs = np.asarray(out.get("out_probs", np.ones(len(out["out_obj_ids"]))))
        for k, obj in enumerate(np.asarray(out["out_obj_ids"]).tolist()):
            m = np.asarray(out["out_binary_masks"][k]).astype(bool)
            if m.any():
                per_frame[resp["frame_index"]].append((id_of(int(obj)), float(probs[k]), m))


def track_text(predictor, images, prompts, thr, id_offset=0):
    """文本提示轨迹: {帧位置: [(轨迹 id, prob, mask)]}, {轨迹 id: prompt}。"""
    per_frame, track_prompt = defaultdict(list), {}
    sid = predictor.handle_request(dict(type="start_session", resource_path=images, offload_video_to_cpu=True))["session_id"]
    for p_idx, prompt in enumerate(prompts):
        predictor.handle_request(dict(type="reset_session", session_id=sid))
        predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt,
                                      output_prob_thresh=thr))
        before = {t for v in per_frame.values() for t, _, _ in v}
        _collect(predictor, sid, thr, per_frame, lambda o, p=p_idx: id_offset + p * 1000 + o + 1)
        for t in {t for v in per_frame.values() for t, _, _ in v} - before:
            track_prompt[t] = prompt
    predictor.handle_request(dict(type="close_session", session_id=sid))
    return per_frame, track_prompt


def track_targets(predictor, images, targets, positions, W, H, thr, mask_root):
    """目标实例轨迹: 每个目标一个跟踪对象, 在其提示帧以框 (角点) 或 mask 指定后双向传播。"""
    per_frame = defaultdict(list)
    sid = predictor.handle_request(dict(type="start_session", resource_path=images, offload_video_to_cpu=True))["session_id"]
    predictor.handle_request(dict(type="reset_session", session_id=sid))
    prompt_pos = []
    for k, t in enumerate(targets):
        for p in [t] + t.get("extra_prompts", []):  # 补提示与主提示属同一跟踪对象
            pos = positions[p["frame"]]
            prompt_pos.append(pos)
            if p["prompt"] == "mask":
                mask = np.asarray(Image.open(os.path.join(mask_root, p["mask"]))) > 0
                predictor.handle_request(dict(type="add_mask", session_id=sid, frame_index=pos, obj_id=k + 1, mask=mask))
            else:
                x0, y0, x1, y1 = p["box_xyxy"]
                pts = torch.tensor([[x0 / W, y0 / H], [x1 / W, y1 / H]], dtype=torch.float32)
                predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=pos, obj_id=k + 1,
                                              points=pts, point_labels=torch.tensor([2, 3], dtype=torch.int32)))
    _collect(predictor, sid, thr, per_frame, lambda o: TARGET_ID_BASE + o, start=min(prompt_pos))
    predictor.handle_request(dict(type="close_session", session_id=sid))
    return per_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lattice", required=True, help="跟踪帧清单 (<序列> <关联帧序号> <rgb 相对路径>)")
    ap.add_argument("--publish", default=None, help="只写这些帧的轨迹图 (v2 publish.txt); 不给时写全部跟踪帧")
    ap.add_argument("--reference-mask-version", default=None,
                    help="已发布 mask 版本 (如 v1); 在参考网格帧上把新轨迹映射到物体编号")
    ap.add_argument("--reference-sam3", default=None,
                    help="v1 SAM3 轨迹目录; 与 --designations 一起区分未排除轨迹与映射失败")
    ap.add_argument("--designations", default=None, help="v1 designations.json")
    ap.add_argument("--map-min", type=float, default=MAP_MIN, help="轨迹与参考物体的重叠比例阈值")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS_DEFAULT))
    ap.add_argument("--targets", default=None, help="目标实例清单 (targets_v1.json)")
    ap.add_argument("--score-thr", type=float, default=0.5)
    ap.add_argument("--max-chunk", type=int, default=600)
    args = ap.parse_args()
    if args.publish and not args.reference_mask_version:
        raise SystemExit("--publish 需要 --reference-mask-version 以保持已确认的物体身份")
    if args.publish and (not args.reference_sam3 or not args.designations):
        raise SystemExit("--publish 需要 --reference-sam3 与 --designations 以区分未排除轨迹与映射失败")
    if args.reference_sam3 and os.path.abspath(args.out) == os.path.abspath(args.reference_sam3):
        raise SystemExit("--out 不能等于 --reference-sam3; 新跟踪须独立保存")

    from sam3.model_builder import build_sam3_video_predictor

    rows = defaultdict(list)
    for line in open(args.lattice):
        seq, idx, rel = line.split()
        rows[seq].append((int(idx), rel))
    publish = defaultdict(set)
    if args.publish:
        for line in open(args.publish):
            seq, idx, _ = line.split()
            publish[seq].add(int(idx))
    targets = {}
    if args.targets:
        with open(args.targets) as f:
            targets = json.load(f)["sequences"]
    designations = {}
    if args.designations:
        with open(args.designations) as f:
            designations = json.load(f)["sequences"]
    mask_root = os.path.dirname(os.path.abspath(args.targets)) if args.targets else None
    seqs = args.sequences or sorted(rows)

    t0 = time.time()
    predictor = build_sam3_video_predictor(gpus_to_use=[0])
    print(f"[sam3-video] model loaded in {time.time() - t0:.1f}s; sequences {seqs}", flush=True)

    for seq in seqs:
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        frames = rows[seq]
        positions = {idx: pos for pos, (idx, _) in enumerate(frames)}
        images = [Image.open(os.path.join(args.root, rel)).convert("RGB") for _, rel in frames]
        W, H = images[0].size
        n_chunks = 1 if seq in targets else -(-len(images) // args.max_chunk)
        per_frame, track_prompt = defaultdict(list), {}
        for c in range(n_chunks):
            lo, hi = c * len(images) // n_chunks, (c + 1) * len(images) // n_chunks
            pf, tp = track_text(predictor, images[lo:hi], args.prompts, args.score_thr, id_offset=c * 10000)
            for pos, v in pf.items():
                per_frame[lo + pos] += v
            track_prompt.update(tp)
        target_frames = track_targets(predictor, images, targets[seq], positions, W, H, args.score_thr,
                                      mask_root) if seq in targets else {}

        pub = publish.get(seq) if args.publish else None
        if pub is not None:
            missing = pub - {idx for idx, _ in frames}
            if missing:
                raise SystemExit(f"{seq}: publish 帧不在跟踪清单: {sorted(missing)[:5]} ...")
        ref_dir = os.path.join(args.root, seq, f"mask_{args.reference_mask_version}") \
            if args.reference_mask_version else None
        ref_sam3_dir = os.path.join(args.reference_sam3, seq) if args.reference_sam3 else None
        os.makedirs(os.path.join(args.out, seq), exist_ok=True)
        tracks = defaultdict(lambda: dict(frames=[], probs=[]))
        overlap = defaultdict(lambda: defaultdict(int))       # 新轨迹 × 旧 mask 物体
        overlap_track = defaultdict(lambda: defaultdict(int))  # 新轨迹 × 旧 SAM3 轨迹
        track_px = defaultdict(int)
        n_pub = 0
        for pos, (idx, rel) in enumerate(frames):
            ids = np.zeros((H, W), np.uint16)
            layers = sorted(per_frame.get(pos, []), key=lambda x: x[1]) + list(target_frames.get(pos, []))
            for tid, prob, m in layers:  # 文本轨迹按概率升序, 目标最后写入
                ids[m] = tid
            for tid, prob, _ in layers:
                if (ids == tid).any():
                    tracks[tid]["frames"].append(idx)
                    tracks[tid]["probs"].append(prob)
            ref = None
            old_tracks = None
            if ref_dir is not None:
                ref_path = os.path.join(ref_dir, os.path.basename(rel))
                if os.path.exists(ref_path):
                    with Image.open(ref_path) as im:
                        if im.mode not in ("P", "L"):
                            raise ValueError(f"{ref_path}: 参考 mask 须为调色板或灰度 PNG, 实为 {im.mode}")
                        ref = np.array(im)
            if ref_sam3_dir is not None:
                old_path = os.path.join(ref_sam3_dir, os.path.basename(rel))
                if os.path.exists(old_path):
                    old_tracks = cv2.imread(old_path, cv2.IMREAD_UNCHANGED)
                    if old_tracks is not None and old_tracks.ndim != 2:
                        raise ValueError(f"{old_path}: 旧轨迹图须为单通道 uint16, 实为 {old_tracks.shape}")
            if ref is not None or old_tracks is not None:
                for tid in np.unique(ids[ids > 0]):
                    m = ids == tid
                    track_px[int(tid)] += int(m.sum())
                    if ref is not None:
                        for obj in np.unique(ref[m]):
                            if obj > 0:
                                overlap[int(tid)][int(obj)] += int((m & (ref == obj)).sum())
                    if old_tracks is not None:
                        for old in np.unique(old_tracks[m]):
                            if old > 0:
                                overlap_track[int(tid)][int(old)] += int((m & (old_tracks == old)).sum())
            if pub is None or idx in pub:
                Image.fromarray(ids).save(os.path.join(args.out, seq, os.path.basename(rel)))
                n_pub += 1
        out = {}
        for t, v in sorted(tracks.items()):
            is_target = _is_target(t)
            out[str(t)] = dict(source="target" if is_target else "text",
                               prompt=targets[seq][t - TARGET_ID_BASE - 1]["note"] if is_target else track_prompt[t],
                               frames=v["frames"], mean_prob=round(float(np.mean(v["probs"])), 4))
        with open(os.path.join(args.out, seq, "tracks.json"), "w") as f:
            json.dump(out, f, indent=1)
        track_map = {}
        for t in sorted(tracks):
            px = track_px.get(int(t), 0)
            best_obj, best_cnt = 0, 0
            if overlap.get(int(t)):
                best_obj, best_cnt = max(overlap[int(t)].items(), key=lambda kv: kv[1])
            info = classify_track(int(t), px, dict(overlap_track.get(int(t), {})),
                                  dict(overlap.get(int(t), {})), designations.get(seq, {}), args.map_min)
            info.update(source=out[str(t)]["source"], prompt=out[str(t)]["prompt"],
                        track_px=int(px), overlap=int(best_cnt),
                        ratio=round(float(best_cnt / px), 4) if px else 0.0,
                        mask_object=int(best_obj))
            track_map[str(t)] = info
        with open(os.path.join(args.out, seq, "track_map.json"), "w") as f:
            json.dump(track_map, f, indent=1)
        status_counts = {s: sum(v.get("status") == s for v in track_map.values())
                         for s in ("mapped", "not_excluded", "unmapped", "ambiguous")}
        n_mapped = status_counts["mapped"]
        el, peak = time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30
        with open(os.path.join(args.out, seq, "meta.json"), "w") as f:
            json.dump(dict(model="facebook/sam3 (video predictor)", sam3_commit=sam3_commit(), prompts=args.prompts,
                           targets=targets.get(seq, []), score_thr=args.score_thr, gpu=torch.cuda.get_device_name(0),
                           torch=torch.__version__, input="original (distorted) RGB, lattice frames",
                           n_frames=len(frames), n_chunks=n_chunks,
                           reference_mask_version=args.reference_mask_version,
                           reference_sam3=args.reference_sam3, designations=args.designations,
                           map_min=args.map_min,
                           publish_frames=n_pub if pub is not None else len(frames),
                           n_mapped=n_mapped,
                           n_unmapped=status_counts["unmapped"] + status_counts["ambiguous"],
                           status_counts=status_counts,
                           seconds=round(el, 1), peak_mem_gib=round(peak, 2)), f, indent=1)
        n_t = sum(v["source"] == "target" for v in out.values())
        print(f"[{seq}] {len(frames)} frames, {len(out) - n_t} text tracks, {n_t} target tracks "
              f"({sum(len(tracks[t]['frames']) for t in tracks if _is_target(t))} target frames), "
              f"publish {n_pub if pub is not None else len(frames)}, status {status_counts}, "
              f"{el:.0f}s, peak {peak:.1f} GiB", flush=True)
    predictor.shutdown()


if __name__ == "__main__":
    main()
