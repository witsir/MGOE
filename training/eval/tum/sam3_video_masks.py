"""TUM 适配的 SAM3 视频跟踪: people / chair 文本提示, 在 lattice 会话上传播。

复用 Bonn sam3_video_masks.py 的视频模型加载、文本提示、传播与轨迹输出逻辑，只替换输入/输出约定：
  - 输入是 tum_masks.py export-frames 生成的 lattice.json（~10 fps 网格 + 全部冻结评估帧；
    RGB 时间断档处已切成会话）；不在 Bonn 的网格帧/参考 mask/目标实例/静态地图认定上运行。
  - 输出 <out>/<seq>/<grid:06d>.png（uint16 轨迹 id，0 = 背景）与 tracks.json / chunks.json / meta.json。
  - 轨迹 id = 全局分块号 * 2000 + 提示词序号 * 1000 + 对象 id + 1（uint16 内）。
本脚本不修改 Bonn 的任何行为。运行环境: ProcessData (SAM3)，原生 bf16 卡 (A40 / L20)。

用法:
  python training/eval/tum/sam3_video_masks.py --lattice <lattice.json> --root <seq root> --out <out>
"""
import argparse
import json
import os
import subprocess
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

PROMPTS_DEFAULT = ("people", "chair")
GROUP_STRIDE = 1000
CHUNK_STRIDE = 10000


def sam3_commit():
    import sam3
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=os.path.dirname(os.path.dirname(sam3.__file__))).strip()
    except Exception:
        return None


def _collect(predictor, sid, thr, per_frame, id_of, start=None):
    req = dict(type="propagate_in_video", session_id=sid, output_prob_thresh=thr)
    if start is not None:
        req["start_frame_index"] = start
    for resp in predictor.handle_stream_request(req):
        out = resp["outputs"]
        probs = np.asarray(out.get("out_probs", np.ones(len(out["out_obj_ids"]))))
        for k, obj in enumerate(np.asarray(out["out_obj_ids"]).tolist()):
            m = np.asarray(out["out_binary_masks"][k]).astype(bool)
            if m.any():
                per_frame[resp["frame_index"]].append((id_of(int(obj)), float(probs[k]), m))


def track_text_seeded(predictor, images, prompts, thr, id_offset=0, seed_fracs=(0.0,)):
    """文本提示在多个 seed 帧上分别起会话（text prompt 只在指定帧做检测，帧 0 无人时
    后续不会自动补检；多 seed 覆盖人物后入场/镜头转开的情形）。每个 (seed, prompt) 一个独立
    轨迹组，id = id_offset + group*GROUP_STRIDE + obj + 1；传播方向默认 both。"""
    per_frame, track_prompt = defaultdict(list), {}
    n = len(images)
    seeds = sorted({int(round(f * (n - 1))) for f in seed_fracs})
    sid = predictor.handle_request(dict(type="start_session", resource_path=images,
                                        offload_video_to_cpu=True))["session_id"]
    group = 0
    for seed in seeds:
        for prompt in prompts:
            predictor.handle_request(dict(type="reset_session", session_id=sid))
            predictor.handle_request(dict(type="add_prompt", session_id=sid, frame_index=seed,
                                          text=prompt, output_prob_thresh=thr))
            before = {t for v in per_frame.values() for t, _, _ in v}
            _collect(predictor, sid, thr, per_frame,
                     lambda o, g=group: id_offset + g * GROUP_STRIDE + o + 1, start=seed)
            for t in {t for v in per_frame.values() for t, _, _ in v} - before:
                track_prompt[t] = prompt
            if per_frame:
                mx = max(t for v in per_frame.values() for t, _, _ in v)
                if mx >= id_offset + (group + 1) * GROUP_STRIDE:
                    raise RuntimeError(f"轨迹 id {mx} 超过组上限; 增大 GROUP_STRIDE 或分块")
            group += 1
    predictor.handle_request(dict(type="close_session", session_id=sid))
    return per_frame, track_prompt, seeds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lattice", required=True, help="tum_masks.py export-frames 的 lattice.json")
    ap.add_argument("--root", required=True, help="TUM 原始序列根 (含 <seq>/rgb.txt, <seq>/rgb/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS_DEFAULT))
    ap.add_argument("--score-thr", type=float, default=0.5)
    ap.add_argument("--max-chunk", type=int, default=600)
    ap.add_argument("--seed-fracs", nargs="+", type=float, default=[0.0],
                    help="文本提示的 seed 帧（块内比例，如 0 0.5）；多 seed 覆盖后入场人物")
    ap.add_argument("--sequences", nargs="*", default=None)
    args = ap.parse_args()

    from sam3.model_builder import build_sam3_video_predictor

    lattice = json.load(open(args.lattice))
    seqs = args.sequences or sorted(lattice["sequences"])
    t0 = time.time()
    predictor = build_sam3_video_predictor(gpus_to_use=[0])
    print(f"[sam3-tum] model loaded in {time.time() - t0:.1f}s; sequences {seqs}", flush=True)

    for seq in seqs:
        t_seq = time.time()
        torch.cuda.reset_peak_memory_stats()
        info = lattice["sequences"][seq]
        frames = info["frames"]
        os.makedirs(os.path.join(args.out, seq), exist_ok=True)
        tracks = defaultdict(lambda: dict(frames=[], probs=[]))
        all_track_prompt = {}
        chunks = []
        chunk_global = 0
        for si, session in enumerate(info["sessions"]):
            for ci in range(0, len(session), args.max_chunk):
                grids = session[ci:ci + args.max_chunk]
                images = [Image.open(os.path.join(args.root, seq, frames[str(g)]["rgb"])).convert("RGB")
                          for g in grids]
                per_frame, track_prompt, seeds = track_text_seeded(
                    predictor, images, args.prompts, args.score_thr,
                    id_offset=chunk_global * CHUNK_STRIDE, seed_fracs=args.seed_fracs)
                all_track_prompt.update(track_prompt)
                W, H = images[0].size
                for pos, g in enumerate(grids):
                    ids = np.zeros((H, W), np.uint16)
                    for tid, prob, m in sorted(per_frame.get(pos, []), key=lambda x: x[1]):
                        ids[m] = tid
                    for tid, prob, _ in per_frame.get(pos, []):
                        if (ids == tid).any():
                            tracks[tid]["frames"].append(int(g))
                            tracks[tid]["probs"].append(prob)
                    Image.fromarray(ids).save(os.path.join(args.out, seq, f"{int(g):06d}.png"))
                chunks.append(dict(chunk=chunk_global, session=si,
                                   grids=[int(g) for g in grids], seeds=seeds,
                                   n_tracks=len({t for v in per_frame.values() for t, _, _ in v})))
                chunk_global += 1
                print(f"[{seq}] session {si} chunk {chunk_global - 1}: {len(grids)} frames, "
                      f"{chunks[-1]['n_tracks']} tracks, {time.time() - t_seq:.0f}s", flush=True)
                del images
        out_tracks = {}
        for tid, v in sorted(tracks.items()):
            out_tracks[str(tid)] = dict(source="text", prompt=all_track_prompt.get(tid, "unknown"),
                                        frames=v["frames"],
                                        mean_prob=round(float(np.mean(v["probs"])), 4))
        with open(os.path.join(args.out, seq, "tracks.json"), "w") as f:
            json.dump(out_tracks, f, indent=1)
        with open(os.path.join(args.out, seq, "chunks.json"), "w") as f:
            json.dump(chunks, f, indent=1)
        el, peak = time.time() - t_seq, torch.cuda.max_memory_allocated() / 2 ** 30
        with open(os.path.join(args.out, seq, "meta.json"), "w") as f:
            json.dump(dict(model="facebook/sam3 (video predictor)", sam3_commit=sam3_commit(),
                           prompts=args.prompts, seed_fracs=args.seed_fracs,
                           score_thr=args.score_thr,
                           input="TUM original RGB (undistorted for fr3; fr2 as distributed), lattice frames",
                           lattice=os.path.abspath(args.lattice),
                           selection_digest=lattice.get("selection_digest"),
                           n_frames=len(frames), n_chunks=chunk_global,
                           sessions=[len(s) for s in info["sessions"]],
                           gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                           seconds=round(el, 1), peak_mem_gib=round(peak, 2)), f, indent=1)
        print(f"[{seq}] {len(frames)} frames, {len(out_tracks)} tracks, {chunk_global} chunks, "
              f"{el:.0f}s, peak {peak:.1f} GiB", flush=True)
    predictor.shutdown()


if __name__ == "__main__":
    main()
