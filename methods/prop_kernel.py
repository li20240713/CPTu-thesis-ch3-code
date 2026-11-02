"""
methods/prop_kernel.py — 本文方法：Boussinesq 弹性加权桩端平均（单一真相源）。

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

    σz/q = 1 − [1 + (a/z)²]^(-3/2) = 1 − [ ξ²/(1 + ξ²) ]^(3/2)

令 ξ = |z − z_tip| / a，该式从 1（桩端处）单调衰减至 0，形状本身即为权重：

    w(ξ) = 1 − [ ξ² / (1 + ξ²) ]^(3/2)

论文表述改写成**分段形式**：分母用两侧的发展/感知距离直接表示（圆盘半径
a = d/ξ_max），中间量 ξ 与 a 不出现：

    w(z) = 1 − [ (z−z_tip)² / ((z−z_tip)² + (d_d/ξ_max)²) ]^{3/2},  z ≥ z_tip（下侧）
    w(z) = 1 − [ (z_tip−z)² / ((z_tip−z)² + (d_s/ξ_max)²) ]^{3/2},  z < z_tip（上侧）

    截断（窗口）：z_tip − d_s ≤ z ≤ z_tip + d_d

二者完全等价：代码按 ξ/a 实现（见 `boussinesq_weight`，其中 a = d/ξ_max），
论文按分段式书写。

要点：
* 指数 3/2 来自弹性解，**无自由拟合指数**（旧核的 3、2.5 已废弃）；
* 强度修正项 k2 已删除——归一化卷积只认 w 的相对形状，逐点再乘一个
  "强层加权"属于同一强度被计入两次（双重计数）；
* 本核**不含 ρ**，w 不依赖被卷积信号 ⇒ 层内为线性算子（旧核的
  逐点 ρ 驱动导致 w 依赖 qc 本身，非线性）。

尺度层级（2026-10-25 定：Prandtl → a_eff → χ → d_d / d_s）
----------------------------------------------------------
**一级量**（由 Prandtl 机构锚定，几何算在 `methods/prop_prandtl.py`）：

a_eff = χ·D/2    下侧等效影响尺度（Boussinesq 圆盘半径）。
                 由 Prandtl 对数螺旋滑裂面的最大竖向深度 d_d^P(φ) 给出：

                     a_eff(φ) ≡ d_d^P(φ) / ξ_max,
                     ξ_max ≡ 2·d_d^P(30°)/D = 3.1706（由 a_eff(30°)=D/2 锚定）

χ(φ)  = a_eff(φ)/a_eff(30°) = d_d^P(φ)/d_d^P(30°)
                 （深度比与半径比恒等，二者只差常数 ξ_max）
                 = 0.85/1.00/1.20/1.48（φ = 25/30/35/40°）。
a_s   = η·a_eff  上侧等效影响尺度（核的分母，上侧）。

**派生量**（距离层级，字母对称，且就是窗口的两个端点）：

d_d   = ξ_max·a_eff = d_d^P = 1.585·χ·D
                 下侧**发展距离**（= Prandtl 破坏区深度本身）。
d_s   = η·d_d    上侧**感知距离**（sensing distance）。
                 **η = 1（默认）由线性保持性唯一确定**，不须标定（见下）。
                 符号取 η 而不用 κ：本仓库中 κ/β 已被 De Beer 法的螺旋角占用。

⚠ 距离对 (d_d, d_s) 与尺度对 (a_eff, a_s) 恒差 ξ_max = 3.17 倍，**不可互换**：
d_d 是"影响多深"，a_eff 是"等效圆盘多大半径"。

为什么 η = 1（2026-10-26 定；此前"η 待标定"的表述已废）
------------------------------------------------------
桩端以下（developing）是承载力机构，可用塑性力学定界；桩端以上（sensing）
是桩土相对位移下的侧阻耦合（荷载传递问题），无对应解析解。故 η **不能**由力学给出。

但 η 可由**无偏性**唯一确定：核是归一化加权平均（Σw = 1），读数是"窗口加权质心处"
的土强度，质心偏移即一阶矩 μ₁ = 0.2603(1−η)D（见 `kernel_moments`）。在真值为线性的
均匀剖面上偏差 δ = μ₁·(dq/dz)/q̄，**δ = 0 ⇔ μ₁ = 0 ⇔ η = 1**。
Randolph (2004) 均匀 NC 高岭土（6–14 m）实证：η=1 → δ=+0.04%、RMSE 1.50 kPa；
η=2 → −6.33%（理论 −6.48%）；η=3 → −12.50%（理论 −12.95%）。

⚠ η 的**可辨识性**取决于剖面在一个直径内的相对梯度 (dq/dz)D/q：
Randolph 锥尺度约 12–16%（可辨识），而桩端尺度中位仅 0.64%、P90 3.21%
→ η=2 也只造成 0.17%（中位）偏差，**低于数据噪声与 α 的不确定度**。
故 Amaliahaven / Zhang 上"η 扫描无内部极小"不是数据不足，而是**桩端处 η 本就不可辨识**；
取 η=1 有理论兜底，不必（也不能）硬标定。

⚠ 关于 Hammer (2022) 的 d_s / d_d（**数值口径见
`6_method_analysis/thin_layer_sensing_developing_distance.md` §3.2，此处不另立数值**）：
该文刻画的是**锥尖**在薄层中的过渡效应，单位是锥径 d_c，砂近对称（2–3 d_c）、
黏 d_s ≈ 1 d_c 而 d_d 2–6 d_c（长值仅在贯入下卧软层时出现）。它是**锥尺度、薄层识别**
的量，**不可直接移植到桩径 D 尺度的桩端核**；若照搬 η = d_s/d_d，黏土将给出 ≈1/6，
而该值在 Randolph 黏土剖面上会系统性高估 5.4%（实测 η=1 处仅 +0.04%）→ **被数据排除**。
可借用的只有定性机制差异（砂近对称、黏下侧在特定层序下更长）。
⚠ 术语冲突提示：本文的 d_s / d_d 与 Hammer 的 d_s / d_d **同名、同层级（都是
"距离"），但不同尺度**——本文是桩径 D 尺度（d_d = 1.585χD），Hammer 是锥径 d_c
尺度的薄层过渡量；论文中同时出现二者时应加下标区分（如 d_{s,pile} 与 d_{s,cone}）。
"""
from __future__ import annotations

import numpy as np

from . import prop_prandtl as _pr

# numpy>=2.0 将 np.trapz 重命名为 np.trapezoid
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# ---- 尺度参数（物理来源见模块 docstring，几何算在 prop_prandtl.py）----
CHI_DEFAULT = 1.0      # a_eff = χ·D/2；1.0 ↔ φ=30°（中密砂锚定）
ETA_DEFAULT = 1.0      # d_s = η·d_d（上侧感知距离）；1.0 ↔ 上下对称，由线性保持性
                       # （一阶矩 μ₁ = 0.2603(1−η)D = 0）确定的无偏默认值，非拟合值
XI_MAX = _pr.xi_max_from_phi(_pr.REF_PHI)   # = d_d/a_eff ≈ 3.17（距离与半径之比，
                                            #   由锚定确定，与 φ 无关）

# ---- 折减系数（文献值，非拟合量）----
ALPHA_NEN = 0.70       # NEN 9997-1 打入桩（不沿用其 15 MPa 截断）

# χ 的物理区间：对应 φ ∈ [25°, 40°]
CHI_BOUNDS = (_pr.chi_from_phi(25.0), _pr.chi_from_phi(40.0))


def chi_from_phi(phi_deg):
    """由内摩擦角给 χ = a_eff(φ)/a_eff(30°) = d_d^P(φ)/d_d^P(30°)，夹断于
    CHI_BOUNDS（φ 25–40°）。

    几何见 `methods/prop_prandtl.py`；此处只做委托，不重复实现。
    """
    return float(np.clip(_pr.chi_from_phi(phi_deg), *CHI_BOUNDS))


def a_effective(D, chi=CHI_DEFAULT):
    """下侧等效影响尺度 a_eff = χ·D/2 = d_d/ξ_max，单位 m（**一级量**）。

    来源：Prandtl 滑裂面最大竖向深度 d_d^P(φ) 除以锚定常数 ξ_max（见
    `prop_prandtl.a_eff_from_phi`）；χ = 1（φ=30°）时 a_eff = D/2。
    """
    D = float(D)
    if D <= 0:
        raise ValueError("D 必须为正（单位 m）")
    return float(chi) * D / 2.0


def a_eff_from_phi(phi_deg, D):
    """由 φ 直接给 Prandtl 尺度 a_eff = χ(φ)·D/2（一级量，单位 m）。"""
    return a_effective(D, chi_from_phi(phi_deg))


def a_sensing(D, chi=CHI_DEFAULT, eta=ETA_DEFAULT):
    """上侧等效影响尺度 a_s = η·χ·D/2 = d_s/ξ_max，单位 m。"""
    return float(eta) * a_effective(D, chi)


def d_developing(D, chi=CHI_DEFAULT, xi_max=XI_MAX):
    """下侧**发展距离** d_d = ξ_max·a_eff = 1.585·χ·D，单位 m（派生量）。

    数值上就等于 Prandtl 破坏区深度 d_d^P（φ=30° 锚定 1.585D）；
    同时就是下侧的截断位置（窗口下界 z_tip + d_d）。
    """
    return a_effective(D, chi) * float(xi_max)


def d_sensing(D, chi=CHI_DEFAULT, eta=ETA_DEFAULT, xi_max=XI_MAX):
    """上侧**感知距离** d_s = η·d_d = ξ_max·η·χ·D/2，单位 m。

    η 无解析解；默认 1.0 由线性保持性（无偏性）确定，桩端尺度上不可辨识，
    故不按待标定参数处理。同时就是上侧的截断位置（窗口上界 z_tip − d_s）。
    """
    return float(eta) * d_developing(D, chi, xi_max)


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
    chi   : 尺度因子 χ = a_eff(φ)/a_eff(30°)，见 chi_from_phi。
    eta   : 上/下侧尺度比（1 = 对称）；上侧感知距离 d_s = η·d_d。
    xi_max: 距离与圆盘半径之比（默认 3.17）；截断发生在 |z_rel| > d 处，
            即下侧 d_d = 1.585·χ·D、上侧 d_s = η·d_d。
    normalize : 'integral'（∑w=1，卷积用）/'tip'（峰值=1，核形状图用）/
                'none'（原始 w，现已自截断）

    返回与 z_rel 同形的权重数组。
    """
    z_rel = np.asarray(z_rel, dtype=float)
    # 圆盘半径 a = d / ξ_max（下侧 a_eff = χD/2，上侧 a_s = η·χD/2）
    a_d = a_effective(D, chi)
    a = np.where(z_rel < 0.0, float(eta) * a_d, a_d)
    w = boussinesq_weight(z_rel, a)
    w = np.where(np.abs(z_rel) <= a * float(xi_max), w, 0.0)   # 截断处即 d_d / d_s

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
    """返回 (上侧范围, 下侧范围) = (d_s, d_d)，单位 m（正数）。

    截断位置就是两个距离本身：窗口为 [z_tip − d_s, z_tip + d_d]。
    """
    return (d_sensing(D, chi, eta, xi_max),
            d_developing(D, chi, xi_max))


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


def kernel_moments(D, chi=CHI_DEFAULT, eta=ETA_DEFAULT, xi_max=XI_MAX,
                   n=20001):
    """核的**矩**（窗口完整、不受剖面边界影响时的理论值）。

        μ_k = ∫ (z' − z_tip)^k · w(z' − z_tip) dz' / ∫ w dz'

    返回 (μ₁, μ₂)，单位分别为 m、m²。用途：把卷积写成矩展开

        K[q](z) = q(z) + μ₁·q'(z) + ½·μ₂·q''(z) + …

    * **μ₁ 是窗口加权质心相对桩端的偏移**（m，正=偏下）：线性剖面上
      K[q] − q = μ₁·q'，即**线性保持性只由 μ₁ 决定**；
      μ₁ = 0 ⇔ η = 1（上下对称）。实测 μ₁ ≈ 0.2603·(1 − η)·D。
    * μ₂ 决定**曲率（二阶）响应**，是核"宽度/形状"的唯一入口；
      在近线性剖面上 μ₂ 项量级极小（Randolph2004 上仅 0.2%），
      故**均匀场地对核的尺度与形状无辨识力**。
    """
    up, dn = kernel_extent(D, chi=chi, eta=eta, xi_max=xi_max)
    r = np.linspace(-up, dn, int(n))
    w = proposed_kernel(r, D, chi=chi, eta=eta, xi_max=xi_max,
                        normalize="none")
    i0 = _trapz(w, r)
    if i0 <= 1e-12:
        return float("nan"), float("nan")
    return float(_trapz(w * r, r) / i0), float(_trapz(w * r * r, r) / i0)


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
