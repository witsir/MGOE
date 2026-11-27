"""MoRe Full-Attention adapter: native VGGT-style camera head, no global alignment.

The official README entry (``training/config/omniworld_full.yaml`` + ``pretrained/more_full.pt``)
is used.  The repository's ``eval/relpose/run.sh`` refers to an absent
``full_attn_test_v11`` config and ``pretrained/full/model.pt``; those files do not exist
at the frozen commit and are therefore not used.  Sky segmentation / PLY export from
``inference.py`` is visualization-only and is intentionally skipped for pose evaluation.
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


def _load_model(repo: str, cfg_doc: dict):
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    config_rel = cfg_doc.get("config", "training/config/omniworld_full.yaml")
    config_path = os.path.join(repo, config_rel)
    if not os.path.exists(config_path):
        raise FileNotFoundError(config_path)
    ckpt_path = os.path.join(repo, cfg_doc["checkpoint"])
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)
    config_dir = os.path.dirname(os.path.abspath(config_path))
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name=config_name)
    model = instantiate(cfg.model, _recursive_=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint state is {type(state)}")
    if all(str(k).startswith("module.") for k in state):
        state = {str(k)[7:]: v for k, v in state.items()}
    model_keys = set(model.state_dict())
    missing = sorted(model_keys - set(state))
    unexpected = sorted(set(state) - model_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint/model key mismatch: missing={missing[:20]} unexpected={unexpected[:20]}")
    model.load_state_dict(state, strict=True)
    return model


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
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        dev = torch.device("cuda")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device required")
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        t_load = time.time()
        model = _load_model(repo, cfg_doc).to(dev).eval()
        load_s = time.time() - t_load
        images = load_and_preprocess_images(paths).to(dev)
        images_input = images[None]
        sync_cuda()
        torch.cuda.reset_peak_memory_stats()
        t_fwd = time.time()
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=dtype):
                tokens, ps_idx, _ = model.aggregator(images_input)
                pose_enc = model.camera_head(tokens, first_token=True)[-1]
                extrinsic, intrinsic = pose_encoding_to_extri_intri(
                    pose_enc, images_input.shape[-2:])
        sync_cuda()
        forward_s = time.time() - t_fwd
        ext_cw = extrinsic[0].detach().float().cpu().numpy()
        int_np = intrinsic[0].detach().float().cpu().numpy() if intrinsic is not None else None
        native = dict(extrinsics_cw=ext_cw)
        if int_np is not None:
            native["intrinsics"] = int_np
        save_prediction(args.output_dir, ext_cw, doc, native=native)
        save_pairs(args.output_dir, doc, [], "feed_forward_all_frames", False)
        save_timing(args.output_dir, dict(load_s=round(load_s, 3),
                                          forward_s=round(forward_s, 3),
                                          total_s=round(time.time() - t0, 3)),
                    extra=dict(devices=1, model="MoRe Full Attention",
                               dtype=dtype.__str__().replace("torch.", ""),
                               peak_mem_mb=peak_mem_mb(), precision=precision_name()))
        write_json(os.path.join(args.output_dir, "status.json"),
                   dict(status="success", native="extrinsics_cw from camera_head"))
        print(f"[more_fa] {doc['sample_id']} n={len(paths)} load={load_s:.1f}s "
              f"fwd={forward_s:.1f}s peak={peak_mem_mb():.0f}MB")
        return 0
    except Exception as e:
        write_json(os.path.join(args.output_dir, "status.json"),
                   dict(status="failed", error=f"{type(e).__name__}: {e}",
                        traceback=traceback.format_exc()[-4000:]))
        print(f"[more_fa] FAIL {e}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
