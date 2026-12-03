# MGOE: Mask-Guided Object Exclusion for Feed-Forward 3D Reconstruction

Official implementation of **MGOE: Mask-Guided Object Exclusion for Feed-Forward 3D Reconstruction**.

[Paper](https://arxiv.org/abs/2611.37560) | [PDF](https://arxiv.org/pdf/2611.37560) | [HTML](https://arxiv.org/html/2611.37560v1) | [Citation](#citation)

## Abstract

We introduce **MGOE**, a mask-guided framework that enables feed-forward 3D reconstruction to exclude user-specified objects and recover background geometry supported by other input views. Dynamic objects can disrupt reconstruction, while even static objects may be unwanted in scene representations used by downstream applications. Deleting unwanted points after reconstruction does not itself recover the occluded background or correct camera pose errors caused by object motion.

We train the model through **geometry-guided synthetic occlusion**, masking surfaces observed in other views while retaining their original geometric supervision. We study feature-wise linear modulation (FiLM) and attention bias as alternative mask-conditioning mechanisms, yielding `MGOE(FiLM)` and `MGOE(AttnBias)`, respectively.

The FiLM variant yields stronger object exclusion on real dynamic scenes, reducing median background depth AbsRel from **0.2457 to 0.0257** and median foreground leakage from **84.01% to 2.74%** on Bonn relative to a controlled fine-tuning baseline. Evaluations on four clean-scene benchmarks further demonstrate that this configuration preserves general-purpose geometric reconstruction performance while improving selected metrics over a controlled fine-tuning baseline.

## Implementation

This release instantiates MGOE on the pretrained [VGGT](https://github.com/facebookresearch/vggt) backbone and includes the training pipeline, mask-conditioned models, evaluation tools, and interactive point-cloud visualization.

- **Geometry-Guided Synthetic Occlusion**: Uses multi-view ground-truth depth and camera poses to place synthetic occluders on cross-view-observable surfaces while preserving original geometric supervision.
- **Mask Conditioning**: Injects binary exclusion masks via zero-initialized, bias-free **FiLM** token modulation (`MGOE(FiLM)`, main configuration) or learnable key-side **Attention Bias** (`MGOE(AttnBias)`), keeping empty-mask forward passes strictly identity-preserving.
- **Cross-View Appearance Recovery**: Post-hoc geometric color transfer (with optional local affine boundary color correction) restores masked point-cloud appearance from unmasked source views without altering predicted depth or camera poses.

> **Naming note.** OCCAM was the development name of this project; MGOE is the method name used in the paper and this release. Some code identifiers, environment variables, and paths retain the OCCAM name for compatibility with existing configurations and experiment artifacts. We plan to consolidate these names under MGOE after the rebuttal period. For now, please use the identifiers shown in the documentation and examples.

---

## TODO

- [x] Release core model, training, inference, Cross-View Appearance Recovery, and evaluation code
- [ ] Upload pretrained **MGOE** checkpoints (`MGOE(FiLM)` and controlled ablation weights) to **Hugging Face** for direct download
- [ ] Release curated dynamic evaluation masks & derived benchmark metadata on **Hugging Face** (Bonn `mask_v2` annotations, TUM `frames_v1` + confirmed person/chair masks, and synthetic diagnostic suite)
- [ ] Release offline dataset-preprocessing scripts & filtered metadata lists for training (`CA-1M` capture lists & LiDAR checks, `ScanNet++` mesh-depth renderer & LiDAR checks, `KITTI-360` static-depth splatting)
- [ ] Provide lightweight example sequences and masks for one-command demo verification

---

## Repository Structure

```text
MGOE/
├── vggt/                        # Model architecture (VGGT backbone, FiLM MaskEncoder, Attention Bias, heads)
├── inference/                   # Multi-view object-exclusion CLI, Cross-View Appearance Recovery, 3D viewer
├── training/
│   ├── config/                  # Hydra configs (default recipe, two-stage schedule, paper ablations)
│   ├── data/                    # Six-dataset loaders & geometry-guided synthetic occlusion generator
│   ├── eval/                    # Bonn, TUM, RE10K, ScanNet, DTU, ETH3D, and synthetic diagnostic evaluators
│   ├── analysis/                # Mask-conditioning attention analysis & auxiliary RGB diagnostics
│   ├── train.py                 # Training & CPU dry-run entrypoint
│   ├── trainer.py               # Distributed two-stage trainer
│   └── loss.py                  # Camera, depth, and auxiliary appearance objectives
├── requirements.txt             # Base inference dependencies (PyTorch 2.3.1, NumPy < 2)
├── requirements_train.txt       # Additional training & evaluation dependencies
└── pyproject.toml               # Editable package definition
```

---

## Installation

### 1. Main Environment (Training, Evaluation & Inference)

Python `>= 3.10` with CUDA 12.1 and PyTorch `2.3.1` is recommended (`numpy` is pinned to `<2` for compatibility with PyTorch 2.3.x):

```bash
conda create -y -n mgoe python=3.10
conda activate mgoe

# Install PyTorch 2.3.1 (adjust index-url to match your CUDA version if needed)
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

# Install inference + training/evaluation dependencies and editable package
pip install -r requirements_train.txt
pip install opencv-python scipy plyfile trimesh
pip install -e . --no-build-isolation
```

### 2. Interactive 3D Viewer Environment (Optional, No GPU Required)

To inspect output `.npz` point clouds interactively in `viser` without perturbing the `numpy<2` constraint of the main environment, use a separate lightweight viewer environment:

```bash
conda create -y -n mgoe_viser python=3.10
conda run -n mgoe_viser pip install "numpy>=1.26,<2" "viser==1.0.30"
```

---

## Checkpoints

- **MGOE Pretrained Weights**: Pretrained checkpoints (including our main `MGOE(FiLM)` model) will be released on **Hugging Face** (see [TODO](#todo)).
- **Pretrained VGGT Initialization (`VGGT-1B`)**: For two-stage fine-tuning or running the stock VGGT baseline, download `model.pt` from [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) and place it at `training/vggt_ckpt/vggt_1b.pt`.

### Paper Variants and Config Mapping

`--ablation` must match the architecture of `--ckpt` (automatically verified before loading full weights):

| Paper Name | `--ablation` | Synthetic Occlusion | Mask Conditioning | Auxiliary Loss |
|---|---|---|---|---|
| `VGGT` (pretrained stock) | `A0_ft` | — | — | — |
| `VGGT-ft` (controlled fine-tuning) | `A0_ft` | Off | Off | Off |
| `Aug-only` | `A1` | On | Off | Off |
| **`MGOE(FiLM)` (Main)** | **`A2`** | **On** | **FiLM** | **Off** |
| `MGOE(AttnBias)` | `A5_attnbias` | On | Key-side Attention Bias | Off |
| `MGOE(FiLM+AttnBias)` | `A2b` | On | FiLM + Attention Bias | Off |
| `MGOE(FiLM)+RGB` | `A3_noBias` | On | FiLM | RGB Completion Head |
| `MGOE(FiLM)+GeoPhoto` | `A2_geo` | On | FiLM | Reprojected Photometric |
| `MGOE(AttnBias)+GeoPhoto` | `A5_attnbias_geo` | On | Key-side Attention Bias | Reprojected Photometric |

---

## Inference & Visualization

Run all `inference` commands from the repository root.

### 1. Multi-View Object Exclusion

Prepare an image directory and a paired mask directory (sorted filenames matched 1-to-1; any non-zero pixel in the mask is treated as excluded, or select specific instance IDs with `--mask-ids`). Masked regions are dilated at source resolution (`--dilate`, default `5` px) and filled with the ImageNet mean (`--fill mean`). Pass `--geo` to enable post-hoc **Cross-View Appearance Recovery**:

```bash
python -m inference.cli infer \
    --ckpt /path/to/mgoe_film.pt \
    --ablation A2 \
    --images-dir /path/to/scene/images \
    --masks-dir /path/to/scene/masks \
    --name demo_scene \
    --num-frames 16 \
    --dilate 5 \
    --geo \
    --out-dir outputs/inference
```

For clean-scene reconstruction without masks (all-zero conditioning mask on `MGOE(FiLM)`):

```bash
python -m inference.cli infer \
    --ckpt /path/to/mgoe_film.pt \
    --ablation A2 \
    --images-dir /path/to/scene/images \
    --raw \
    --num-frames 16 \
    --out-dir outputs/inference
```

Outputs are written to a self-describing directory under `--out-dir`:
- `cloud.npz`: Back-projected 3D point cloud, per-point confidence, mask flags, camera poses, and transferred color layers (`rgb_geo`, `rgb_geo_blend`, `geo_source`).
- `panel.jpg` & `panel_appearance.jpg`: Multi-view depth and appearance summary panels.
- `frames/`: Lossless per-frame PNG visualizations (`clean`, `masked`, `depth`, `occ_mask`).
- `manifest.json`: Full run metadata and Cross-View Appearance Recovery coverage statistics.

### 2. Interactive 3D Point-Cloud Viewer

```bash
conda run -n mgoe_viser python -m inference.cli view \
    outputs/inference/demo_scene__A2__fill-mean__n16__dil5/cloud.npz \
    --port 8080
```

Multiple `cloud.npz` files from different models can be passed together to compare reconstructions under a shared camera viewpoint and shared display normalization.

---

## Training

### 1. Dataset Mixture & Derived Preprocessing Inputs

MGOE trains on a fixed six-dataset mixture (**CA-1M : ScanNet++ : Hypersim : BlendedMVS : KITTI-360 : Co3Dv2 = 30 : 15 : 15 : 15 : 15 : 10**). Point `OCCAM_DATA_ROOT` (and optional per-dataset overrides) to your prepared dataset root, as configured in [`training/config/cluster/default_cluster.yaml`](training/config/cluster/default_cluster.yaml):

```bash
export OCCAM_DATA_ROOT=/path/to/datasets
```

In addition to official raw dataset releases (`Hypersim`, `BlendedMVS`, and `Co3Dv2` with OpenCV-converted training annotations in `co3d_anno_dir`), three loaders consume offline derived targets and quality-filtering tables (to be released alongside the training preprocessing bundle; see [TODO](#todo)):

- **CA-1M** ([`training/data/datasets/ca1m.py`](training/data/datasets/ca1m.py)): per-capture WebDataset tar byte-offset indices (`<ca1m_dir>/meta/<video_id>.npz`), official scene-disjoint capture lists (`all_train_captures.tsv` / `all_val_captures.tsv`), and GT-vs-device-LiDAR consistency tables (`ca1m_lidar_check`).
- **ScanNet++** ([`training/data/datasets/scannetpp.py`](training/data/datasets/scannetpp.py)): undistorted `640×480` registered iPhone frames with ray-cast laser-mesh depth (`iphone_mesh_640_v1` in `scannetpp_derived`) and synchronous iPhone LiDAR consistency tables (`scannetpp_lidar_check`).
- **KITTI-360** ([`training/data/datasets/kitti360.py`](training/data/datasets/kitti360.py)): z-buffered static accumulated point-cloud depth (`static_depth_r6_v3`) and 3-px dilated dynamic vehicle/person exclusion masks (`kitti360_derived`).

### 2. Two-Stage Fine-Tuning (`MGOE(FiLM)`)

`train.py` must be launched from inside the `training/` directory. Both stages run with `bf16` mixed precision on 4 GPUs (800 steps/epoch; 8 epochs in Stage 1 + 16 epochs in Stage 2 = 19,200 steps total):

```bash
cd training

# Optional CPU startup & config validation (requires prepared dataset paths in OCCAM_DATA_ROOT)
python train.py --dry-run ablation=A2 phase=phase1 exp_name=mgoe_film_p1

# Stage 1 (8 epochs): Freeze DINOv2 + Alternating-Attention backbone; train MaskEncoder & heads
torchrun --standalone --nproc_per_node=4 train.py \
    ablation=A2 \
    phase=phase1 \
    checkpoint.resume_checkpoint_path=vggt_ckpt/vggt_1b.pt \
    exp_name=mgoe_film_p1

# Stage 2 (16 epochs): Unfreeze Alternating-Attention backbone (0.1x base LR); keep DINOv2 frozen
torchrun --standalone --nproc_per_node=4 train.py \
    ablation=A2 \
    phase=phase2 \
    checkpoint.resume_checkpoint_path=logs/mgoe_film_p1/ckpts/checkpoint.pt \
    exp_name=mgoe_film_p2
```

---

## Evaluation

Run evaluation commands from the repository root with `OCCAM_DATA_ROOT` set to your benchmark root.

### 1. Object Exclusion on Bonn RGB-D Dynamic

Evaluation uses the frozen nested multi-view manifest [`training/eval/bonn/windows_v2.json`](training/eval/bonn/windows_v2.json) (`10 ⊂ 16 ⊂ 24` views, `"mask_version": "v2"`).

**Prerequisite annotations (`mask_v2` & static reference)**:
`bonn_dynamic.py freeze` expects published object-ID masks at `<bonn_root>/<seq>/mask_v2/<rgb_filename>` (palette or grayscale PNGs on the raw `640×480` grid, `0` = background) plus the Bonn static ground-truth scan (`rgbd_bonn_groundtruth.ply` or voxelized `derived/rgbd_bonn_groundtruth_vox2mm.npy`):
- **Direct reproduction**: Curated `mask_v2` masks matching the paper will be provided in the Hugging Face evaluation bundle (see [TODO](#todo)).
- **Generating masks from scratch**: Run `bonn_dynamic.py export-frames --manifest training/eval/bonn/windows_v2.json` → track objects with [`training/eval/bonn/sam3_video_masks.py`](training/eval/bonn/sam3_video_masks.py) (using box prompts in [`targets_v1.json`](training/eval/bonn/targets_v1.json) / [`targets_v1_masks/`](training/eval/bonn/targets_v1_masks/)) → `bonn_dynamic.py designate` → `bonn_dynamic.py export-masks --version v2`, followed by manual verification of `<seq>/mask_v2/`.

Once `<seq>/mask_v2/` is in place:

```bash
# Build frozen per-video evaluation cache once
python training/eval/bonn/bonn_dynamic.py freeze \
    --root /path/to/bonn \
    --manifest training/eval/bonn/windows_v2.json \
    --cache-dir outputs/bonn_v2/cache

# Evaluate MGOE(FiLM) across 10, 16, and 24 views
for T in 10 16 24; do
  python training/eval/bonn/bonn_dynamic.py eval \
      --root /path/to/bonn \
      --ckpt /path/to/mgoe_film.pt \
      --ablation A2 \
      --manifest training/eval/bonn/windows_v2.json \
      --cache-dir outputs/bonn_v2/cache \
      --tier $T \
      --out outputs/bonn_v2/results/n${T}/mgoe_film.json
done
```

### 2. Dynamic-Scene Camera Pose on TUM RGB-D

Uses the frozen 24-view manifest [`training/eval/tum/manifest_v1.json`](training/eval/tum/manifest_v1.json) on extracted TUM Dynamic Objects frame libraries (`OCCAM_TUM_ROOT`; for `--mode masked`, pass confirmed SAM3 masks built via [`training/eval/tum/tum_masks.py`](training/eval/tum/tum_masks.py) or downloaded from the evaluation bundle):

```bash
export OCCAM_TUM_ROOT=/path/to/tum_rgbd/derived/frames_v1

# Raw 24-view pose evaluation
python training/eval/tum/tum_raw_pose.py eval \
    --ckpt /path/to/mgoe_film.pt \
    --ablation A2 \
    --manifest training/eval/tum/manifest_v1.json \
    --out outputs/tum/raw_pose/mgoe_film
```

External dynamic-pose baseline adapters and unified Sim(3) scoring (`MoRe-FA`, `Easi3R-DUSt3R`, `MonST3R-GO`) are provided in [`training/eval/baselines/`](training/eval/baselines/).

### 3. Controlled Synthetic Occlusion Diagnostic

Procedural BlenderProc scene generation, multi-condition inference (`supported`, `unsupported`, `sham`), depth recovery scoring, and foreground-direction residual (`FG`) evaluation are provided in [`training/eval/synthetic_background/`](training/eval/synthetic_background/).

### 4. Clean-Input Geometry Benchmarks

All clean-input evaluations feed unmodified RGB and an all-zero conditioning mask to mask-conditioned models (`CleanForwardModel` in [`training/eval/runner.py`](training/eval/runner.py)). Note that Co3D pose evaluation (`co3d_pose.py`) uses PyTorch3D-convention evaluation annotations generated via [`training/eval/vendor/preprocess_co3d.py`](training/eval/vendor/preprocess_co3d.py), distinct from OpenCV training annotations:

```bash
# RealEstate10K (10 views, camera pose AUC)
python training/eval/re10k_pose.py --ckpt /path/to/mgoe_film.pt --ablation A2 --out outputs/eval/re10k.json

# ScanNet (10 views, nested clip protocol, depth AbsRel & delta < 1.25)
python training/eval/scannet_depth.py --ckpt /path/to/mgoe_film.pt --ablation A2 \
    --clip-mode nested --num-views 10 --pool-size 24 --out outputs/eval/scannet_n10.json

# DTU (10 views, 3 view-sampling seeds, Overall Chamfer error in mm)
for S in 0 1 2; do
  python training/eval/dtu_mvs.py --ckpt /path/to/mgoe_film.pt --ablation A2 \
      --num-views 10 --view-seed $S --out outputs/eval/dtu_n10_s${S}.json
done

# ETH3D (24 views, scene-level Sim(3) point-map Overall error in m; build GT cache first via eth3d_gt.py)
python training/eval/eth3d_pointmap.py --ckpt /path/to/mgoe_film.pt --ablation A2 \
    --num-views 24 --view-seed 0 --stage forward --pred-dir outputs/eval/eth3d_pred \
    --out outputs/eval/eth3d_fwd.json
python training/eval/eth3d_pointmap.py --num-views 24 --view-seed 0 --stage metrics \
    --pred-dir outputs/eval/eth3d_pred --gt-cache /path/to/eth3d_gt_cache \
    --evaluator /path/to/ETH3DMultiViewEvaluation --out outputs/eval/eth3d_n24.json
```

---

## Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{zhang2026mgoe,
  title         = {{MGOE}: Mask-Guided Object Exclusion for Feed-Forward {3D} Reconstruction},
  author        = {Yuhang Zhang and S{\"o}ren Schwertfeger},
  year          = {2026},
  eprint        = {2611.37560},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.37560}
}
```

---

## Acknowledgements & License

This codebase builds upon [VGGT](https://github.com/facebookresearch/vggt) by Meta Platforms, Inc. and affiliates. Distribution and derivative modifications are provided under the [VGGT License](LICENSE.txt).
