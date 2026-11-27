# VGGT Evaluation

This repository contains code to reproduce the evaluation results presented in the VGGT paper.

## Table of Contents

- [Camera Pose Estimation on Co3D](#camera-pose-estimation-on-co3d)
  - [Model Weights](#model-weights)
  - [Setup](#setup)
  - [Dataset Preparation](#dataset-preparation)
  - [Running the Evaluation](#running-the-evaluation)
  - [Expected Results](#expected-results)
- [Checklist](#checklist)

## Camera Pose Estimation on Co3D

### Model Weights

We have addressed a minor bug in the publicly released checkpoint related to the TrackHead configuration. Specifically, the `pos_embed` flag was incorrectly set to `False`. The following checkpoint incorporates this fix by fine-tuning the tracker head with `pos_embed` as `True` while preserving all other parameters. This fix will be merged into the main branch in a future update.

```bash
wget https://huggingface.co/facebook/VGGT_tracker_fixed/resolve/main/model_tracker_fixed_e20.pt
```

Note: The default checkpoint remains functional, though you may observe a slight performance decrease (approximately 0.3% in AUC@30) when using Bundle Adjustment (BA). If using the default checkpoint, ensure you set `pos_embed` to `False` for the TrackHead. This modification only affects tracking-based evaluations and has no impact on feed-forward estimation performance, as tracking is not utilized in the feed-forward approach.

### Setup

Install the required dependencies:

```bash
# Install VGGT as a package
pip install -e .

# Install evaluation dependencies
pip install pycolmap==3.10.0 pyceres==2.3

# Install LightGlue for keypoint detection
git clone https://github.com/cvg/LightGlue.git
cd LightGlue
python -m pip install -e .
cd ..
```

### Dataset Preparation

1. Download the Co3D dataset from the [official repository](https://github.com/facebookresearch/co3d)

2. Preprocess the dataset (approximately 5 minutes):
```bash
python preprocess_co3d.py --category all \
    --co3d_v2_dir /YOUR/CO3D/PATH \
    --output_dir /YOUR/CO3D/ANNO/PATH
```

   Replace `/YOUR/CO3D/PATH` with the path to your downloaded Co3D dataset, and `/YOUR/CO3D/ANNO/PATH` with the desired output directory for the processed annotations. Note that the processed data here uses the PyTorch3D camera convention, while the annotation files we provided for training on Hugging Face have already been converted to the OpenCV convention.



### Running the Evaluation

Choose one of these evaluation modes:

```bash
# Standard VGGT evaluation
python test_co3d.py \
    --model_path /YOUR/MODEL/PATH \
    --co3d_dir /YOUR/CO3D/PATH \
    --co3d_anno_dir /YOUR/CO3D/ANNO/PATH \
    --seed 0

# VGGT with Bundle Adjustment
python test_co3d.py \
    --model_path /YOUR/MODEL/PATH \
    --co3d_dir /YOUR/CO3D/PATH \
    --co3d_anno_dir /YOUR/CO3D/ANNO/PATH \
    --seed 0 \
    --use_ba
```




### Expected Results

#### Quick Evaluation
Full evaluation on Co3D can take a long time. For faster trials, you can run with ```--fast_eval```. This does exactly the same but limiting to evaluate over at most 10 sequence per category.

Use `--fast_eval` to test on a subset of data (max 10 sequences per category):

- Feed-forward estimation:
  - AUC@30: 89.98
  - AUC@15: 83.89
  - AUC@5: 67.45
  - AUC@3: 56.65

- With Bundle Adjustment (`--use_ba`):
  - AUC@30: 90.52
  - AUC@15: 85.08
  - AUC@5: 70.69
  - AUC@3: 61.32

#### Full Evaluation

- Feedforward estimation achieves a Mean AUC@30 of 89.5% (slightly higher than the 88.2% reported in the paper due to implementation differences)
- With Bundle Adjustment, you can expect a Mean AUC@30 between 90.5% and 92.5%

> **Note:** For simplicity, this script did not optimize the inference speed, so timing results may differ from those reported in the paper. For example, when using ba, keypoint extractor models are re-initialized for each sequence rather than being loaded once.

## ETH3D 官方评估工具

本轮 ETH3D v2 只使用 ETH3D 官方发布的 GT 与官方 Multi-View Evaluation 程序；不构建
`GroundTruthCreator`（训练集已提供官方 eval scans + MLP 与 official depth）。

| 工具 | 仓库 | 固定 commit |
|---|---|---|
| Multi-View Evaluation | https://github.com/ETH3D/multi-view-evaluation | `0daa4f4de036d47d37a6ba054c51fd66642ef896` |
| Camera model implementations | https://github.com/ETH3D/camera-model-implementations | `d1bb0163229925f44ce9b52b384ab458f42712ba` |
| Dataset pipeline（语义核对，未运行） | https://github.com/ETH3D/dataset-pipeline | `e09275b39b30c9c59abf535b849fcc539dc03efd` |

### 构建 Multi-View Evaluation

官方 CMakeLists 有三处会阻止现代工具链编译/链接的问题，需在本地 clone 做构建兼容性修改
（不改算法）：

1. `cmake_minimum_required(VERSION 2.8)`：CMake 4 已移除 <3.5 兼容，改为 `3.10`。
2. `add_definitions("-O2 -msse2 -msse3 -std=c++11")`：该 `-std=c++11` 会覆盖
   `CMAKE_CXX_STANDARD 17`，而 PCL 1.14 的头文件使用 C++14 generic lambda，导致
   `lambda(int)` 与 `PCLPointField` 不匹配的编译错误；改为 `-std=c++17`。
3. `find_package(PCL 1.7 REQUIRED)` 会链接全部 PCL 组件（含 visualization/VTK/Qt6）；
   conda 环境里 Qt6Gui 的 EGL 符号在链接期找不到（`undefined reference to eglSwapBuffers`
   等）。改为只请求实际使用的组件：
   `find_package(PCL 1.7 REQUIRED COMPONENTS common io search kdtree octree)`。
   这不会改变 evaluator 的 accuracy/completeness 算法。

依赖为 Boost、Eigen、PCL 与 OpenMP；推荐用独立 conda 环境（避免系统 OpenCV/PCL 版本冲突）：

```bash
conda create -y -n eth3d_eval -c conda-forge cmake ninja cxx-compiler eigen boost-cpp pcl
conda activate eth3d_eval
git clone https://github.com/ETH3D/multi-view-evaluation.git
git -C multi-view-evaluation checkout 0daa4f4de036d47d37a6ba054c51fd66642ef896
cd multi-view-evaluation
# cmake_minimum_required(VERSION 2.8) -> 3.10
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" ..
make -j8
./ETH3DMultiViewEvaluation   # 无参数应打印 usage 并以非 0 退出
```

构建后记录二进制 SHA-256 与构建环境：

```bash
sha256sum ETH3DMultiViewEvaluation
python - <<'PY'
import json, os
print(json.dumps(dict(
    commit="0daa4f4de036d47d37a6ba054c51fd66642ef896",
    cmake=os.popen("cmake --version").read().splitlines()[0],
    compiler=os.popen("g++ --version").read().splitlines()[0],
    prefix=os.environ.get("CONDA_PREFIX"),
), indent=1))
PY
```

`eth3d_official_eval.py` 的 `--evaluator` 指向该二进制；运行 metrics 的进程需要能加载
conda 环境的 PCL/Boost 共享库（激活 `eth3d_eval`，或把 `$CONDA_PREFIX/lib` 加入
`LD_LIBRARY_PATH`）。官方程序使用 OpenMP，批量并行时用 `--workers` 限制每进程线程数。

### 官方参数字面量

`eth3d_official_eval.py` 固定并记录：
`tolerances=0.01,0.02,0.05,0.1,0.2,0.5`、`voxel_size=0.01`、
`beam_start_radius_meters=0.001125`、`beam_divergence_halfangle_deg=0.011`。
这些是官方指标内部参数；不要与输入点云的 voxel downsampling 混淆。
