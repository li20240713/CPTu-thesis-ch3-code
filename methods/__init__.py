"""
methods 包 — 共享算法库（卷积核 + 桩端平均技术 + 工具 + 绘图格式）。
所有分析脚本统一从此处 import，禁止在脚本内重复定义核函数或平均公式。

2026-12-11 起模块按类分入三个子包（包顶层 re-export 保持导入面不变）：
  m00_format    通用格式与工具：plot_style / utils
  m01_literature 文献桩端承载力方法：bd2018 / tl2025 / begemann
                 桩端平均技术：koppejan / lcpc / de_beer / de_border
  m02_proposed  本文方法：prop_kernel / prop_window / prop_phi_cpt

feat/cavity-expansion-window 分支结构
-------------------------------------
1. 本文方法（统一 Boussinesq 权重 a=D/2 + 小孔扩张理论窗口）：
   prop_kernel —— `weight_s` / `qc_avg_window` / `predict_qp_window` / `scan_qp_window`
                  / `boussinesq_weight_xi`（归一化核公式唯一真相源）
                  / `alpha_lcpc` / `alpha_for`（α 唯一真相源：黏土 α(D)，砂土 0.70）
   prop_window —— 窗口公式唯一真相源：`yang_window` / `moyu_window` / `g0_from_casm`
                 / `window_fn` / `proposed_curves` / `proposed_at`
                 （砂土 Yang 2006 / 黏土 Mo & Yu 2017；1_analysis 验证脚本亦引用本模块）
2. 锥尺度滤波核（薄层/过渡区，d_c 尺度）：
   bd2018 / tl2025 / begemann
3. 桩端平均技术（桩径 D 尺度，用于 q_c,avg 代表值）：
   koppejan / lcpc / de_border / de_beer
"""
import numpy as np

# ---- 模块级绑定：支持 `from methods import plot_style as ps` 等写法 ----
from .m00_format import plot_style, utils
from .m01_literature import bd2018, tl2025, begemann, koppejan, lcpc, de_beer, de_border
from .m02_proposed import prop_kernel, prop_window, prop_phi_cpt

from .m02_proposed.prop_kernel import (
    ALPHA_NEN,
    ALPHA_LCPC_SLOPE,
    D_REF_LCPC,
    alpha_for,
    alpha_lcpc,
    boussinesq_weight,
    boussinesq_weight_xi,
    predict_qp_window as predict_qp_boussinesq,
    predict_qp_window,
    qc_avg_window,
    scan_qp_window,
    weight_s,
)
from .m01_literature.bd2018 import (
    bd2018_filter_weights,
    bd2018_forward_filter,
    bd2018_inverse_filter,
)
from .m01_literature.tl2025 import (
    tl2025_filter_weights,
    tl2025_forward_filter,
    tl2025_inverse_filter,
)
from .m01_literature.begemann import begemann_filter
from .m01_literature.koppejan import koppejan_qcavg, koppejan_profile
from .m01_literature.lcpc import lcpc_qcavg, lcpc_profile
from .m01_literature.de_border import de_border_qcavg, de_border_profile
from .m01_literature.de_beer import de_beer_qb, de_beer_profile
from . import prop_window
from .m02_proposed.prop_phi_cpt import (
    GAMMA_EFF_DRY,
    GAMMA_EFF_SAT,
    PA_KPA,
    PHI_CLIP,
    phi_clip_report,
    phi_from_cpt,
    phi_interpolator,
    phi_kulhawy_mayne,
    sigma_v_eff,
)
from .m00_format.utils import (
    DC_STANDARD,
    smooth_data,
    smooth_series,
    sort_xy,
    nanmean_safe,
    get_weights,
    predict_qp,
)

__all__ = [
    # 本文方法（Boussinesq 权重 + 小孔扩张窗口，本分支）
    "boussinesq_weight", "boussinesq_weight_xi", "weight_s", "qc_avg_window",
    "predict_qp_boussinesq", "predict_qp_window", "scan_qp_window",
    "ALPHA_NEN", "ALPHA_LCPC_SLOPE", "D_REF_LCPC", "alpha_lcpc", "alpha_for",
    "prop_window",
    # 锥尺度滤波
    "bd2018_filter_weights", "bd2018_forward_filter", "bd2018_inverse_filter",
    "tl2025_filter_weights", "tl2025_forward_filter", "tl2025_inverse_filter",
    "begemann_filter",
    # 工具与多方法分发
    "DC_STANDARD", "smooth_data", "smooth_series",
    "sort_xy", "nanmean_safe", "get_weights", "predict_qp",
    "koppejan_qcavg", "koppejan_profile",
    "lcpc_qcavg", "lcpc_profile",
    "de_border_qcavg", "de_border_profile",
    "de_beer_qb", "de_beer_profile",
    "AVG_METHODS", "qcavg", "scan_qcavg",
]

# --------------------------------------------------------------------
# 桩端平均技术：统一分发与沿深度扫描
# --------------------------------------------------------------------

#: 参与 qp 预测对比的四个传统平均技术
AVG_METHODS = ("koppejan", "lcpc", "de_border", "de_beer")


def qcavg(method, depth, qc, z_tip, D, **kw):
    """按方法名返回桩端代表值。

    koppejan / lcpc / de_border 返回 q_c,avg（**需再乘 α**）；
    de_beer 返回 q_b（**已含尺度折减，不再乘 α**）。
    """
    if method == "koppejan":
        return koppejan_qcavg(depth, qc, z_tip, D, **kw)
    if method == "lcpc":
        return lcpc_qcavg(depth, qc, z_tip, D, **kw)
    if method == "de_border":
        return de_border_qcavg(depth, qc, z_tip, D, **kw)
    if method == "de_beer":
        return de_beer_qb(depth, qc, z_tip, D, **kw)
    raise ValueError(f"unknown averaging method: {method}")


def scan_qcavg(depth, qc, D, method, z_range=None, step=0.05, **kw):
    """沿深度扫描 q_c,avg（或 de_beer 的 q_b），用于画剖面曲线。

    z_range 默认取 [D, z_max − D]，避开端部窗口不完整处。
    """
    z, q = sort_xy(depth, qc)
    lo, hi = (D, z.max() - D) if z_range is None else z_range
    if not (hi > lo):
        return np.array([]), np.array([])

    if method == "de_beer":            # 一次算完整条曲线再切片（无需逐点扫描）
        return de_beer_profile(z, q, D, z_range=(lo, hi), **kw)
    if method == "koppejan":
        return koppejan_profile(z, q, D, z_range=(lo, hi), step=step, **kw)
    if method == "lcpc":
        return lcpc_profile(z, q, D, z_range=(lo, hi), step=step, **kw)
    if method == "de_border":
        return de_border_profile(z, q, D, z_range=(lo, hi), step=step, **kw)
    raise ValueError(f"unknown averaging method: {method}")
