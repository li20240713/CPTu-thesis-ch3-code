"""
paths.py — 集中管理数据 / 输出根路径，避免脚本内写死相对路径。
"""
from __future__ import annotations

import os
import sys

# Code/ 目录（本文件位于 Code/paths.py）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "0_Data")
# 脚本**生成**的数据（几何参数表、评价指标等）统一放 0_Data/generated/<主题>/，
# 与"来源数据"（文献/场地原始数据）分开：前者可重跑复现，后者不可。
GENERATED_DIR = os.path.join(DATA_DIR, "generated")
OUTPUT_DIR = os.path.join(BASE_DIR, "5_Output")
# 各场地数据的结果汇总（跨脚本产出的场地级结果表），编号 6。
RESULT_DIR = os.path.join(BASE_DIR, "6_result")


def add_data_path() -> str:
    """把 0_Data/ 插入 sys.path，使其下的数据加载模块可直接 import。

    数据自带的加载层（如 amaliahaven_data.py）放在 0_Data/ 下随数据走，
    不在 Code/ 根，故引用前需先调用本函数：

        import paths
        paths.add_data_path()
        from amaliahaven_data import find_cpt
    """
    if DATA_DIR not in sys.path:
        sys.path.insert(0, DATA_DIR)
    return DATA_DIR


def data(*parts) -> str:
    """拼接 0_Data 下的路径。"""
    return os.path.join(DATA_DIR, *parts)


def output(*parts) -> str:
    """拼接 5_Output 下的路径（自动建目录）。"""
    p = os.path.join(OUTPUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def generated(*parts) -> str:
    """拼接 0_Data/generated 下的路径（自动建目录）。

    用于脚本运行过程中产出的**数据文件**（CSV/表格），与图件（放 5_Output/）分开。
    既有子目录：
        method_geometry/  核与破坏机构几何参数表（χ–φ、核权重采样等）
        application/      工程应用算例的逐桩结果
    （原 validation/ 已于 2026-12-11 迁至 6_result/，见 paths.result()）
    """
    p = os.path.join(GENERATED_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def result(*parts) -> str:
    """拼接 6_result 下的路径（自动建目录）。

    放各场地数据的结果汇总：验证/消融指标明细（原 0_Data/generated/validation/，
    2026-12-11 迁入）与今后新产出的场地级结果表，与图件（5_Output/）分开。
    """
    p = os.path.join(RESULT_DIR, *parts)
    os.makedirs(os.path.dirname(p) or p, exist_ok=True)
    return p
