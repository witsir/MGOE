"""Easi3R adapter: official DUSt3R ViT-L backbone + attention masks + global optimization.

This is a pose-only subset of ``demo.py``'s official non-interactive branch:
load images -> first Easi3R alignment to obtain attention masks -> re-inference with
masks -> official global optimization.  Visualization exports (ffmpeg videos, GLB,
attention maps) are omitted because they do not affect poses.  No SAM2 refinement is
used (``sam2_mask_refine=False``); RAFT flow remains part of the official optimization.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (c2w_to_cw, load_input, peak_mem_mb, precision_name,
                     save_pairs, save_prediction, save_timing, sync_cuda, write_json)


def _timed_global_alignment():
    from dust3r.cloud_opt import base_opt
    times = []
    orig = base_opt.BasePCOptimizer.compute_global_alignment

    def wrapped(self, *a, **kw):
        t = time.time()
        try:
            return orig(self, *a, **kw)
        finally:
            times.append(time.time() - t)

    base_opt.BasePCOptimizer.compute_global_alignment = wrapped
    return times


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--config-json", required=True)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    doc, paths = load_input(args.input_dir)
    cfg_doc = json.load(open(args.config_json))
    repo = cfg_doc.get("repo_dir") or os.getcwd()
    t0 = time.time()
    try:
        import torch
        import demo
        from dust3r.model import AsymmetricCroCo3DStereo

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device required")
        ckpt = os.path.join(repo, cfg_doc["checkpoint"])
        if not os.path.exists(ckpt):
            raise FileNotFoundError(ckpt)
        t_load = time.time()
        model = AsymmetricCroCo3DStereo.from_pretrained(ckpt).to("cuda")
        load_s = time.time() - t_load

        t_imgs = time.time()
        imgs, width, height, video_fps = demo.load_images(
            paths, size=512, verbose=False, dynamic_mask_root=None, fps=0,
            num_frames=200, return_img_size=True)
        if len(imgs) != len(paths):
            raise ValueError(f"load_images returned {len(imgs)} != {len(paths)}")
        pairs = demo.make_pairs(imgs, scene_graph="swinstride-5-noncyclic",
                                prefilter=None, symmetrize=True)
        pair_idx = [(int(a["idx"]), int(b["idx"])) for a, b in pairs]
        save_pairs(args.output_dir, doc, pair_idx, "swinstride-5-noncyclic", True)
        load_images_s = time.time() - t_imgs

        sync_cuda()
        torch.cuda.reset_peak_memory_stats()
        t_inf = time.time()
        output = demo.inference(pairs, model, "cuda", batch_size=1, verbose=False)
        scene = demo.global_aligner(
            output, device="cuda", mode=demo.GlobalAlignerMode.PointCloudOptimizer,
            verbose=False, shared_focal=True, temporal_smoothing_weight=0.0,
            translation_weight=1.0, flow_loss_weight=0.0, flow_loss_start_epoch=0.1,
            flow_loss_thre=25, use_self_mask=True, num_total_iter=300,
            empty_cache=False, batchify=True, use_atten_mask=True,
            sam2_mask_refine=False)
        atten_masks = scene.dynamic_masks
        infer1_s = time.time() - t_inf
        del pairs, output, scene
        torch.cuda.empty_cache()

        for i, img in enumerate(imgs):
            img["atten_mask"] = atten_masks[i].cpu().unsqueeze(0)
        pairs = demo.make_pairs(imgs, scene_graph="swinstride-5-noncyclic",
                                prefilter=None, symmetrize=True)
        t_inf2 = time.time()
        output = demo.inference(pairs, model, "cuda", batch_size=1, verbose=False)
        scene = demo.global_aligner(
            output, device="cuda", mode=demo.GlobalAlignerMode.PointCloudOptimizer,
            verbose=False, shared_focal=True, temporal_smoothing_weight=0.0,
            translation_weight=1.0, flow_loss_weight=0.01, flow_loss_start_epoch=0.1,
            flow_loss_thre=25, use_self_mask=True, num_total_iter=300,
            empty_cache=False, batchify=True, use_atten_mask=True,
            sam2_mask_refine=False)
        infer2_s = time.time() - t_inf2

        go_times = _timed_global_alignment()
        scene.compute_global_alignment(init="mst", niter=300, schedule="linear", lr=0.01)
        sync_cuda()
        go_s = float(sum(go_times))
        c2w = scene.get_im_poses().detach().float().cpu().numpy()
        if c2w.shape != (len(paths), 4, 4):
            raise ValueError(f"c2w shape {c2w.shape}")
        try:
            K = scene.get_intrinsics().detach().float().cpu().numpy()
        except Exception:
            K = None
        ext_cw = c2w_to_cw(c2w)
        native = dict(c2w=c2w)
        if K is not None:
            native["intrinsics"] = K
        save_prediction(args.output_dir, ext_cw, doc, native=native)
        save_timing(args.output_dir, dict(load_s=round(load_s, 3),
                                          load_images_s=round(load_images_s, 3),
                                          infer1_s=round(infer1_s, 3),
                                          infer2_s=round(infer2_s, 3),
                                          go_s=round(go_s, 3),
                                          total_s=round(time.time() - t0, 3)),
                    extra=dict(devices=1, model="Easi3R-DUSt3R", viz_exports=False,
                               n_global_alignment_calls=len(go_times),
                               sam2_mask_refine=False, n_pairs=len(pair_idx),
                               precision=precision_name()))
        write_json(os.path.join(args.output_dir, "status.json"),
                   dict(status="success", native="scene.get_im_poses() camera-to-world",
                        n_pairs=len(pair_idx)))
        print(f"[easi3r] {doc['sample_id']} n={len(paths)} load={load_s:.1f}s "
              f"infer={infer1_s + infer2_s:.1f}s go={go_s:.1f}s "
              f"total={time.time() - t0:.1f}s peak={peak_mem_mb():.0f}MB")
        return 0
    except Exception as e:
        write_json(os.path.join(args.output_dir, "status.json"),
                   dict(status="failed", error=f"{type(e).__name__}: {e}",
                        traceback=traceback.format_exc()[-4000:]))
        print(f"[easi3r] FAIL {e}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
