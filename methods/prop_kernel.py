"""
methods/prop_kernel.py — 本文方法：Boussinesq 弹性加权桩端平均（单一真相源）。

feat/cavity-expansion-window 分支（2026-11-09 起）
--------------------------------------------------
本分支采用「**理论窗口 + 统一 Boussinesq 权重**」方案，替代 master 上的
Prandtl/χ 尺度体系：

* **权重（与土性无关）**：
      w(s) = 1 − [ s² / (s² + (D/2)²) ]^(3/2)
  即 Boussinesq 圆盘载荷轴线应力解，圆盘半径 a = D/2（载荷面积等效：
  桩端面积 πD²/4 的等效圆盘），s = z − z_tip，函数关于桩端对称。
* **窗口（随土性变化，唯一土性入口）**：
  - 砂土：Yang (2006) 桩端影响区理论，H_u / H_d 闭式（上下不对称）；
  - 黏土：Mo & Yu (2017) CASM 不排水球形孔扩张弹塑性边界 c，
    H_u = H_d = c − D/2（上下对称）。
  窗口公式实现在 `1_method/prop_sand_yang2006.py` 与
  `1_method/prop_clay_moyu2017.py`（调用本模块的 `qc_avg_window` 完成平均）。
* **折减**：q_p = α·q_c,avg，α = 0.70（NEN 9997-1，与 master 同口径）。

master 上的 χ/η/ξ_max 尺度层级（prop_prandtl）与本分支的分歧：
master 用 Prandtl 机构锚定核的长度尺度 a_eff = χ·D/2；本分支将「权重形状
的衰减长度」（恒为 D/2）与「取数窗口」（小孔扩张理论）解耦——衰减长度
只与载荷面大小有关，窗口才随土性变化。χ、η、ξ_max 在本分支全部移除。

离散口径（§4.3 离散形式）
------------------------
q_c,avg = Σ w_i·q_c,i·Δz_i / Σ w_i·Δz_i；等间距采样 Δz 可约去。实现按
trapz（数值积分）而非逐点求和，对非等间距 CPT 数据自动加权正确。
"""
from __future__ import annotations

import numpy as np

# numpy>=2.0 将 np.trapz 重命名为 np.trapezoid
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# ---- 折减系数（文献值，非拟合量）----
ALPHA_NEN = 0.70       # NEN 9997-1 打入桩（不沿用其 15 MPa 截断）


def boussinesq_weight(z_rel, a):
    """Boussinesq 圆盘载荷轴线应力核（不含截断）。

    z_rel : 相对桩端的距离（m，正=桩端以下）
    a     : 圆盘半径（m）

    返回 w ∈ (0, 1]，桩端处 w=1。
    """
    z_rel = np.asarray(z_rel, dtype=float)
    a = np.asarray(a, dtype=float)
    if np.any(a <= 0):
        raise ValueError("a 必须为正")
    xi2 = np.abs(z_rel) ** 2 / (a * a)          # ξ²，避免 1/ξ² 的除零
    return 1.0 - (xi2 / (1.0 + xi2)) ** 1.5


def weight_s(s, D):
    """统一空间权重 w(s)，圆盘半径恒取 a = D/2（本分支：与土性无关）。

    s : 相对桩端的距离（m，正=桩端以下，负=桩端以上）。
    D : 桩径（m）。方桩/H 桩用等效径 D_eq = sqrt(4A/π)。
    """
    return boussinesq_weight(s, 0.5 * float(D))


def qc_avg_window(depth, qc, z_tip, D, h_up, h_dn, min_points=5):
    """窗口加权平均代表值 q_c,avg（本分支的核心平均算子）。

    窗口 [z_tip − h_up, z_tip + h_dn]（h_up / h_dn 由小孔扩张理论给出，
    砂土不对称、黏土对称）；窗口内权重恒用 w(s)，a = D/2。

    返回 (q_c_avg, coverage)：
        coverage = 窗口内实际数据覆盖长度 / 理论窗口长度 ∈ [0,1]；
        < 0.8 表示窗口被 CPT 记录边界截断，结果需谨慎（调用方可标注）。
    """
    z = np.asarray(depth, dtype=float)
    q = np.asarray(qc, dtype=float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    if z.size < min_points:
        return float("nan"), 0.0

    h_up = max(float(h_up), 0.0)
    h_dn = max(float(h_dn), 0.0)
    if h_up + h_dn <= 0.0:
        return float("nan"), 0.0

    # 数据覆盖比例（窗口被记录边界截断的程度）
    have = max(0.0, min(z_tip, z.max()) - max(z_tip - h_up, z.min()))
    have += max(0.0, min(z_tip + h_dn, z.max()) - z_tip)
    coverage = float(np.clip(have / (h_up + h_dn), 0.0, 1.0))

    s = z - float(z_tip)
    sel = (s >= -h_up) & (s <= h_dn)
    if int(np.count_nonzero(sel)) < min_points:
        return float("nan"), coverage

    w = weight_s(s[sel], D)
    den = float(_trapz(w, z[sel]))
    if den <= 1e-12:
        return float("nan"), coverage
    num = float(_trapz(q[sel] * w, z[sel]))
    return num / den, coverage


def predict_qp_window(depth, qc, z_tip, D, h_up, h_dn, alpha=ALPHA_NEN,
                      return_coverage=False):
    """单点预测：qp = α · q_c,avg（窗口制）。返回 qp（缺测时 nan）。"""
    qa, cov = qc_avg_window(depth, qc, z_tip, D, h_up, h_dn)
    qp = float(alpha) * qa
    return (qp, cov) if return_coverage else qp


def scan_qp_window(depth, qc, D, window_fn, alpha=ALPHA_NEN, z_range=None,
                   step=0.05, min_coverage=0.8):
    """沿深度逐点扫描 qp(z)（窗口制）。

    window_fn : callable(z_tip) → (h_up, h_dn)。窗口随桩端深度处的
                土性参数逐点确定（φ′/I_r/R₀ 等在 z_tip 处取值，窗口内冻结，
                算子保持线性——与 master「χ 层内冻结」同一条纪律）。
    z_range   : 默认 None 时取数据全域（覆盖率不足的点自动置 nan）。
    min_coverage : 低于此覆盖率的点置 nan（不画）。
    """
    z = np.asarray(depth, dtype=float)
    q = np.asarray(qc, dtype=float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    if z.size < 5:
        return np.array([]), np.array([])

    lo = z.min() if z_range is None else float(z_range[0])
    hi = z.max() if z_range is None else float(z_range[1])
    if not (hi > lo):
        return np.array([]), np.array([])

    zs = np.arange(lo, hi + 1e-9, step)
    out = np.full(zs.shape, np.nan)
    for i, zt in enumerate(zs):
        h_up, h_dn = window_fn(float(zt))
        qa, cov = qc_avg_window(z, q, zt, D, h_up, h_dn)
        out[i] = float(alpha) * qa if cov >= min_coverage else np.nan
    return zs, out
