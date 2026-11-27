"""OCCAM 推理管线: 真实序列 + 外部 mask -> 前馈 -> depth 反投影 -> 合并点云。

两个入口, 跑在**两个不同的 conda env** 里:

  infer  (env: vggt)        需要 torch / hydra / vggt, 吃序列吐 npz + panel + manifest
  view   (env: occam_viser) 只需要 numpy + viser, 读 npz 起交互式点云

**本包的 __init__ 与 cli.py 必须保持 torch-free** —— view 子命令跑在没有 torch 的
occam_viser env 里, 顶层多一句 import torch 就会把 viewer 静默弄坏 (ImportError)。
需要 torch 的东西一律在函数体内惰性 import。见 cli.py 的 import 纪律注释。
"""

__all__ = ["__doc__"]
