"""
paths.py — 集中管理数据 / 输出根路径，避免脚本内写死相对路径。
"""
from __future__ import annotations

import os
import sys

# Code/ 目录（本文件位于 Code/paths.py）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "0Data")
OUTPUT_DIR = os.path.join(BASE_DIR, "2Output")


def add_data_path() -> str:
    """把 0Data/ 插入 sys.path，使其下的数据加载模块可直接 import。

    数据自带的加载层（如 amaliahaven_data.py）放在 0Data/ 下随数据走，
    不在 Code/ 根，故引用前需先调用本函数：

        import paths
        paths.add_data_path()
        from amaliahaven_data import find_cpt
    """
    if DATA_DIR not in sys.path:
        sys.path.insert(0, DATA_DIR)
    return DATA_DIR


def data(*parts) -> str:
    """拼接 0Data 下的路径。"""
    return os.path.join(DATA_DIR, *parts)


def output(*parts) -> str:
    """拼接 2Output 下的路径（自动建目录）。"""
    p = os.path.join(OUTPUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
