"""
methods/prop_prandtl.py — Prandtl (1921) 破坏机构几何，χ(φ) 的唯一真相源。

为什么需要这个模块
------------------
本文核的尺度 a_eff = χ·D/2 与截断 ξ_max 都声称"由滑移线给出"。若 χ 只以
四个散点（25/30/35/40°）硬编码在 `prop_kernel.py` 里，则：
  * 无法画 χ(φ) 连续曲线；
  * 无法核对散点是怎么算出来的，改一个数就失去溯源。
本模块把几何从头算一遍，`prop_kernel.py` 的常数从这里导出。

机构几何（y 向下为正，基础宽 B，半宽 b = B/2）
---------------------------------------------
1. 楔形（弹性核）I 区：底边为基础底面，两侧边与水平面成 45° + φ/2，
   顶点 C 位于基础中轴下方

       h = b·tan(45° + φ/2)

2. 扇形（径向剪切）II 区：以基础边缘 B=(b, 0) 为极点的对数螺旋，
   从 C 出发，半径

       r(θ) = r₀·exp(θ·tanφ),   r₀ = |BC| = b / cos(45° + φ/2)

   θ 从 0 转到 π/2（转 90° 后螺旋切线恰与 Rankine 被动区滑裂面
   成 45° − φ/2 仰角，二者相切，几何自洽）。

3. Rankine 被动区 III 区：自螺旋末端沿切线方向直上地表。

破坏深度 d_d 的正确取法
----------------------
d_d = 滑裂面（螺旋段）的最大竖向深度，用 dy/dθ = 0 解出

    ψ₀ = 180° − (45° + φ/2)        （起始半径方向，y 向下坐标系）
    θ* = ψ₀ − (90° − φ)
    d_d = r₀·exp(θ*·tanφ)·cosφ

⚠ 常见错误：把 d_d 写成"楔形深 h + 螺旋末端的深度 r₁·sin(45° − φ/2)"。
这是**把楔形深 h 重复计入一次**——螺旋本身已经包含从 C 出发的那一段，
末端的绝对深度是 r₁·sin(45° − φ/2)，不再是 h 加它。φ=30° 时正确值
d_d = 1.585D，错误算法给 2.104D（偏大 33%）。

尺度层级（2026-10-25 定：Prandtl → a_eff → χ → d_d / d_s）
----------------------------------------------------------
1. 本模块（Prandtl 机构）**唯一"直给"的几何量**是滑裂面最大竖向深度
   d_d^P(φ)（破坏区深度），见 `d_developing`。

2. 锚定出等效影响尺度（Boussinesq 圆盘半径）——本文的**一级尺度量**：

       a_eff(φ) ≡ d_d^P(φ) / ξ_max,      ξ_max ≡ 2·d_d^P(30°)/B = 3.1706

   ξ_max 由"φ=30°（中密砂）时 a_eff = B/2"这一锚定条件确定为**常数**，
   故 a_eff(30°) = D/2。见 `a_eff_from_phi`。

3. χ 定义为 a_eff 的归一化比：

       χ(φ) = a_eff(φ) / a_eff(30°) = d_d^P(φ) / d_d^P(30°)

   （用深度还是用半径归一结果相同，二者恒差常数 ξ_max。）于是 χ(30°) = 1，
   且 ξ_max = d_d/a_eff 为**与 φ 无关的常数**——截断永远发生在同样的
   a_eff 倍数处。

4. 距离层级（派生）：下侧发展距离 d_d = ξ_max·a_eff = d_d^P（即破坏区深度
   本身，也是窗口下界）；上侧感知距离 d_s = η·d_d（η 无解析解，默认 1.0 由
   线性保持性/无偏性确定，见 prop_kernel.py，不按待标定参数处理）。
"""
from __future__ import annotations

import numpy as np

# ---- 约定常数 ----
REF_PHI = 30.0                 # χ=1 的锚定内摩擦角（中密砂）
PHI_RANGE = (20.0, 45.0)       # χ 曲线的计算 / 外推范围
_SPIRAL_TURN = 0.5 * np.pi     # 对数螺旋转角 π/2（Prandtl 机构）


def _check_phi(phi_deg):
    phi = float(phi_deg)
    if not (0.0 <= phi < 90.0):
        raise ValueError("φ 须在 [0°, 90°) 内")
    return phi


def spiral_geometry(phi_deg, B=1.0, n=4001):
    """返回 Prandtl 机构的关键几何量（长度均以 B 归一，再乘 B）。

    返回 dict：
        h        楔形深度
        r0       起始半径 |BC|
        r1       末端半径 r0·exp(π/2·tanφ)
        theta_star  最大深度处的转角
        d_max    滑裂面最大竖向深度（= d_d）
        l_max    滑裂面最大水平延伸（自基础中轴起算）
        theta, x, y  螺旋离散点（用于绘制破坏面）
    """
    phi = np.deg2rad(_check_phi(phi_deg))
    b = 0.5
    h = b * np.tan(np.pi / 4.0 + phi / 2.0)
    r0 = b / np.cos(np.pi / 4.0 + phi / 2.0)
    r1 = r0 * np.exp(_SPIRAL_TURN * np.tan(phi))
    psi0 = np.pi - (np.pi / 4.0 + phi / 2.0)

    theta = np.linspace(0.0, _SPIRAL_TURN, int(n))
    r = r0 * np.exp(theta * np.tan(phi))
    x = b + r * np.cos(psi0 - theta)
    y = r * np.sin(psi0 - theta)

    theta_star = psi0 - (np.pi / 2.0 - phi)
    d_max = r0 * np.exp(theta_star * np.tan(phi)) * np.cos(phi)

    return {
        "phi_deg": float(phi_deg),
        "h": float(h * B),
        "r0": float(r0 * B),
        "r1": float(r1 * B),
        "theta_star": float(theta_star),
        "d_max": float(d_max * B),
        "l_max": float(x.max() * B),
        "theta": theta,
        "x": x * B,
        "y": y * B,
    }


def d_developing(phi_deg, B=1.0):
    """Prandtl 机构直给的破坏区深度 d_d^P(φ)（滑裂面最大竖向深度）。

    单位与 B 一致。这是本模块唯一的一级几何量；a_eff 由它除以 ξ_max 得到，
    χ 由它的比值（≡ a_eff 的比值）得到。
    """
    return spiral_geometry(phi_deg, B)["d_max"]


# ---- 锚定常数：由 a_eff(30°) = B/2 确定的「距离 / 半径」之比 ----
XI_MAX = 2.0 * d_developing(REF_PHI)      # ≈ 3.1706，与 φ 无关


def a_eff_from_phi(phi_deg, B=1.0):
    """本文一级尺度量 a_eff(φ) = d_d^P(φ) / ξ_max（等效影响半径）。

    锚定：a_eff(30°) = B/2（中密砂基准）。χ(φ) 即 a_eff(φ)/a_eff(30°)。
    """
    return d_developing(phi_deg, B) / XI_MAX


def chi_from_phi(phi_deg, ref_phi=REF_PHI, phi_range=PHI_RANGE):
    """χ(φ) = a_eff(φ)/a_eff(ref_phi) = d_d^P(φ)/d_d^P(ref_phi)。

    两种写法等价（a_eff 与 d_d^P 恒差常数 ξ_max），实现按 a_eff 书写以体现
    层级。在 phi_range 内线性插值、区间外夹断；χ = 1 对应 ref_phi（默认 30°），
    即 a_eff = D/2。
    """
    grid = np.linspace(phi_range[0], phi_range[1], 251)
    ref = a_eff_from_phi(ref_phi)
    chis = np.array([a_eff_from_phi(p) / ref for p in grid])
    return float(np.clip(np.interp(float(phi_deg), grid, chis),
                         chis[0], chis[-1]))


def phi_from_chi(chi, ref_phi=REF_PHI, phi_range=PHI_RANGE):
    """χ → φ 反查（用于给定 χ 时说明对应的内摩擦角）。"""
    grid = np.linspace(phi_range[0], phi_range[1], 251)
    ref = a_eff_from_phi(ref_phi)
    chis = np.array([a_eff_from_phi(p) / ref for p in grid])
    return float(np.interp(float(chi), chis, grid))


def xi_max_from_phi(phi_deg=None, ref_phi=REF_PHI):
    """截断位置 ξ_max = d_d / a_eff（距离与等效半径之比）。

    由锚定定义该值**与 φ 无关**，恒为 2·d_d^P(ref_phi)/B ≈ 3.1706
    （≡ d_d^P(30°)/(D/2)）。形参 phi_deg 仅为兼容旧调用保留，不参与计算。

    ⚠ 旧实现误写为 2·d_d^P(ref)/χ(φ)，在 φ≠30° 时会给出 2.14–3.73 的错误值，
    与"ξ_max 与 φ 无关"的声明自相矛盾，已修正。
    """
    return float(2.0 * d_developing(ref_phi))


def chi_table(phi_deg_list, ref_phi=REF_PHI):
    """批量给 (φ, χ, d_d^P/B, a_eff/B) 表，便于写论文正文。

    ⚠ 旧版第三列误为 χ²（d_d 比值再乘 χ），已修正为 d_d^P/B。
    """
    return [(float(p), chi_from_phi(p, ref_phi),
             d_developing(p), a_eff_from_phi(p))
            for p in phi_deg_list]
