"""sys.path bootstrap: 让 inference/ 找到 training/eval/runner.py。

runner.py 自己的模块级代码会把 REPO_ROOT 与 training/ 插进 sys.path, 但要先能 import 到
runner 本身, 所以这里负责 training/eval 这一条。与 training/eval/*.py 里
`sys.path.insert(0, _EVAL_DIR)` + `from runner import load_for_eval` 是同一惯例。

为什么不做成 `import training.eval.runner`: training/eval/ 没有 __init__.py, 而那个目录
**只读不改** (实验在跑, 见本 session 约束), 所以不能靠加 __init__.py 变成包。
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINING_DIR = os.path.join(REPO_ROOT, "training")
TRAINING_EVAL_DIR = os.path.join(TRAINING_DIR, "eval")

for _p in (TRAINING_EVAL_DIR, TRAINING_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
