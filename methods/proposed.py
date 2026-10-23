"""
methods/proposed.py — 本文方法：Boussinesq 弹性加权桩端平均（单一真相源）。

定位（2026-10-22 定）
--------------------
本文是 **qp 预测方法**，不承担薄层分辨。链条最短：

    实测 qc --正向加权平均（桩径 D 尺度）--> q_c,avg --×α--> qp

与 B&D2018 的关系：B&D2018 用同一类核**反向**卷积得到 qc^t、用于识别薄层；
本文**正向**用它取桩端代表值，方向与用途均不同。

核的构造
--------
桩端视为置于半空间表面的刚性圆盘（半径 a，均布压力 q）。轴线上竖向应力
有 Boussinesq 严格解：

    σz/q = 1 − [1 + (a/z)^(-2)]^(-3/2)

令 ξ = |z − z_tip| / a，该式从 1（桩端处）单调衰减至 0，形状本身即为权重：

    w(ξ) = 1 − [ ξ² / (1 + ξ²) ]^(3/2)

要点：
* 指数 3/2 来自弹性解，**无自由拟合指数**（旧核的 3、2.5 已废弃）；
* 强度修正项 k2 已删除——归一化卷积只认 w 的相对形状，逐点再乘一个
  "强层加权"属于同一强度被计入两次（双重计数）；
* 本核**不含 ρ**，w 不依赖被卷积信号 ⇒ 层内为线性算子（旧核的
  逐点 ρ 驱动导致 w 依赖 qc 本身，非线性）。

两个尺度参数
------------
a_eff = χ·D/2    下侧特征尺度。χ(φ) = d_d(φ) / d_d(30°)，几何由
                 `methods/prandtl.py` 计算（对数螺旋滑裂面的最大竖向深度）：
                 φ=25°→0.85、30°→1.00、35°→1.20、40°→1.48，区间 [0.85, 1.48]。
                 φ=30°（中密砂）锚定 d_d = 1.59D，故 ξ_max = d_d/a_eff ≈ 3.17。
a_s   = η·a_eff  上侧特征尺度。**η 无解析解**，须由实测标定（见下）。
                 符号取 η 而不用 κ：本仓库中 κ/β 已被 De Beer 法的螺旋角占用。

为什么上侧只能经验化
--------------------
桩端以下（developing）是承载力机构，可用塑性力学定界；桩端以上（sensing）
是桩土相对位移下的侧阻耦合（荷载传递问题），无对应解析解。二者**不是同一个
物理过程**，故不存在统一力学解，η 必须逐场地标定。

⚠ 关于 Hammer (2022) 的 d_s / d_d：该文的 sensing/developing distance 刻画的是
**锥尖**在薄层中的过渡效应，单位是锥径 d_c（砂 2–3 d_c；黏 sensing≈1 d_c、
developing 4–6 d_c，即黏土 d_d 约为 d_s 的 6 倍）。它是**锥尺度、薄层识别**的
量，**不可直接移植到桩径 D 尺度的桩端核**。可借用的只有定性机制差异
（砂近对称、黏下侧明显更长），数值须在桩尺度上重新标定。
"""
from __future__ import annotations

import numpy as np

from . import prandtl as _pr

# numpy>=2.0 将 np.trapz 重命名为 np.trapezoid
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# ---- 尺度参数（物理来源见模块 docstring，几何算在 prandtl.py）----
CHI_DEFAULT = 1.0      # a_eff = χ·D/2；1.0 ↔ φ=30°（中密砂锚定）
ETA_DEFAULT = 1.0      # a_s = η·a_eff；1.0 ↔ 上下对称（基线）
XI_MAX = _pr.xi_max_from_phi(_pr.REF_PHI)   # 截断：= d_d(30°)/a_eff ≈ 3.17

# ---- 折减系数（文献值，非拟合量）----
ALPHA_NEN = 0.70       # NEN 9997-1 打入桩（不沿用其 15 MPa 截断）

# χ 的物理区间：对应 φ ∈ [25°, 40°]
CHI_BOUNDS = (_pr.chi_from_phi(25.0), _pr.chi_from_phi(40.0))


def chi_from_phi(phi_deg):
    """由内摩擦角给 χ = d_d(φ)/d_d(30°)，夹断于 CHI_BOUNDS（φ 25–40°）。

    几何见 `methods/prandtl.py`；此处只做委托，不重复实现。
    """
    return float(np.clip(_pr.chi_from_phi(phi_deg), *CHI_BOUNDS))


def a_effective(D, chi=CHI_DEFAULT):
    """下侧（developing）特征尺度 a_eff = χ·D/2，单位 m。"""
    D = float(D)
    if D <= 0:
        raise ValueError("D 必须为正（单位 m）")
    return float(chi) * D / 2.0


def boussinesq_weight(z_rel, a):
    """Boussinesq 圆盘载荷轴线应力核（不含截断）。

    z_rel : 相对桩端的距离（m，正=桩端以下）
    a     : 该侧特征尺度（m）

    返回 w ∈ (0, 1]，桩端处 w=1。
    """
    z_rel = np.asarray(z_rel, dtype=float)
    a = np.asarray(a, dtype=float)
    if np.any(a <= 0):
        raise ValueError("a 必须为正")
    xi2 = np.abs(z_rel) ** 2 / (a * a)          # ξ²，避免 1/ξ² 的除零
    return 1.0 - (xi2 / (1.0 + xi2)) ** 1.5


def proposed_kernel(z_rel, D, chi=CHI_DEFAULT, eta=ETA_DEFAULT,
                    xi_max=XI_MAX, normalize="integral"):
    """本文方法卷积权重 w(z)。

    参数
    ----
    z_rel : 相对桩端的距离（**物理距离，单位 m**，正=桩端以下）。
    D     : 桩径（m）。方桩/H 桩用等效径 D_eq = sqrt(4A/π)。
    chi   : 破坏区尺度因子，见 chi_from_phi。
    eta : 上/下侧尺度比（正=对称）。
    xi_max: 截断位置，ξ > xi_max 权重置 0（默认 4.2 → 2.1·χ·D）。
    normalize : 'integral'（∑w=1，卷积用）/'tip'（峰值=1，核形状图用）/
                'none'（原始 w，现已自截断）

    返回与 z_rel 同形的权重数组。
    """
    z_rel = np.asarray(z_rel, dtype=float)
    a_d = a_effective(D, chi)
    a = np.where(z_rel < 0.0, float(eta) * a_d, a_d)
    w = boussinesq_weight(z_rel, a)
    w = np.where(np.abs(z_rel) <= a * float(xi_max), w, 0.0)

    if normalize == "none":
        return w
    if normalize == "integral":
        s = float(np.sum(w))
        return w / s if s > 1e-12 else w
    if normalize == "tip":
        # w(0) ≡ 1（解析值），无需按采样点查找峰值
        return w
    raise ValueError(f"unknown normalize: {normalize}")


def kernel_extent(D, chi=CHI_DEFAULT, eta=ETA_DEFAULT, xi_max=XI_MAX):
    """返回 (上侧范围, 下侧范围)，单位 m（正数）。"""
    a_d = a_effective(D, chi)
    return float(eta) * a_d * float(xi_max), a_d * float(xi_max)


def qc_avg(depth, qc, z_tip, D, chi=CHI_DEFAULT, eta=ETA_DEFAULT,
           xi_max=XI_MAX, min_points=5):
    """桩端加权平均代表值 q_c,avg。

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

    z_rel = z - float(z_tip)
    w = proposed_kernel(z_rel, D, chi=chi, eta=eta, xi_max=xi_max,
                        normalize="none")
    sel = w > 0.0
    if int(np.count_nonzero(sel)) < min_points:
        return float("nan"), 0.0

    den = float(_trapz(w[sel], z[sel]))
    if den <= 1e-12:
        return float("nan"), 0.0
    num = float(_trapz(q[sel] * w[sel], z[sel]))

    up_need, dn_need = kernel_extent(D, chi=chi, eta=eta, xi_max=xi_max)
    total = up_need + dn_need
    have = max(0.0, min(z_tip, z.max()) - max(z_tip - up_need, z.min()))
    have += max(0.0, min(z_tip + dn_need, z.max()) - z_tip)
    coverage = float(np.clip(have / total, 0.0, 1.0)) if total > 0 else 0.0

    return num / den, coverage


def predict_qp(depth, qc, z_tip, D, alpha=ALPHA_NEN,
               chi=CHI_DEFAULT, eta=ETA_DEFAULT, xi_max=XI_MAX,
               return_coverage=False):
    """单点预测：qp = α · q_c,avg。返回 qp（缺测时 nan）。"""
    qa, cov = qc_avg(depth, qc, z_tip, D, chi=chi, eta=eta, xi_max=xi_max)
    qp = float(alpha) * qa
    return (qp, cov) if return_coverage else qp


def scan_qp(depth, qc, D, alpha=ALPHA_NEN, chi=CHI_DEFAULT,
            eta=ETA_DEFAULT, xi_max=XI_MAX, z_range=None, step=0.05,
            min_coverage=0.8, chi_of_z=None):
    """沿深度逐点扫描 qp(z)，用于与实测端阻曲线对比。

    chi_of_z : 可选，callable(z_tip) → χ。用于"χ 随土性变化"（如由 CPT 反演
               φ′ 再取 χ(φ′)）的情形；χ 取桩端所在深度的值，层内仍为常数，
               算子保持线性。给定时默认扫描范围按 χ 上界估算。
    z_range 默认 [z_min + 上侧范围, z_max − 下侧范围]（避开窗口不完整段）。
    min_coverage : 低于此覆盖率的点置 nan（不画）。
    """
    z = np.asarray(depth, dtype=float)
    q = np.asarray(qc, dtype=float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    if z.size < 5:
        return np.array([]), np.array([])

    chi_range = CHI_BOUNDS[1] if chi_of_z is not None else chi
    up, dn = kernel_extent(D, chi=chi_range, eta=eta, xi_max=xi_max)
    lo = z.min() + up if z_range is None else float(z_range[0])
    hi = z.max() - dn if z_range is None else float(z_range[1])
    if not (hi > lo):
        return np.array([]), np.array([])

    zs = np.arange(lo, hi + 1e-9, step)
    out = np.full(zs.shape, np.nan)
    for i, zt in enumerate(zs):
        c = float(chi_of_z(zt)) if chi_of_z is not None else chi
        qa, cov = qc_avg(z, q, zt, D, chi=c, eta=eta, xi_max=xi_max)
        out[i] = float(alpha) * qa if cov >= min_coverage else np.nan
    return zs, out


def predict_qp_profile(depth, qc, z_tips, D, alpha=ALPHA_NEN,
                       chi=CHI_DEFAULT, eta=ETA_DEFAULT, xi_max=XI_MAX,
                       chi_of_z=None):
    """在给定桩端深度序列 z_tips 上逐点预测（χ 可随深度变化）。

    用于与实测 qp 点做指标统计：每个 z_tip 独立做一次加权平均。
    """
    out = []
    for zt in np.atleast_1d(np.asarray(z_tips, dtype=float)):
        c = float(chi_of_z(zt)) if chi_of_z is not None else chi
        out.append(predict_qp(depth, qc, zt, D, alpha=alpha, chi=c,
                              eta=eta, xi_max=xi_max))
    return np.array(out, dtype=float)
