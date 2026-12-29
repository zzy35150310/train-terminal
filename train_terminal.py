#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练终端 · 语料工坊（TrainTerm）—— 语言模型训练数据小工坊（终端版）。

直接运行即进入终端界面；也可以带子命令使用，例如：
    python3 train_terminal.py add-pretrain "今天天气真好，我们去公园吧。"
    python3 train_terminal.py add-sft "为什么天空是蓝色的？" "因为阳光进入大气后，蓝光更容易被散射。"
    python3 train_terminal.py export -f all
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from traint.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())