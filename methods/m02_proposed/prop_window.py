"""
methods/m02_proposed/prop_window.py — 卷积窗口的唯一真相源（小孔扩张理论）。

分支 feat/cavity-expansion-window（2026-11-10）
------------------------------------------------
本分支把「权重」与「窗口」解耦：

    权重  w(s) = 1 − [s²/(s²+(D/2)²)]^(3/2)，a = D/2 恒定（prop_kernel.py）
    窗口  砂土 Yang (2006) 圆柱孔扩张 / 黏土 Mo & Yu (2017) 球形孔扩张（本模块）
    q_p   = α · q_c,avg，α 由 prop_kernel.alpha_for(soil, D) 分口径：
            黏土 α(D)=1−0.5·log10(D/36mm)（ICP-05/LCPC）；砂土/other 0.70（NEN）

本模块把两个验证脚本（1_analysis/proposed/prop_sand_yang2006.py、prop_clay_moyu2017.py）
里的窗口函数提升到 methods/，供 3_apply 各场地脚本与汇总脚本统一调用，
避免同一公式出现多份实现导致口径漂移。两个验证脚本改为 import 本模块。

砂土窗口 Yang (2006)
--------------------
    η_f = 3cosφ′/(3 − sinφ′),  I_r = G/(p′₀ tanφ′),  Δ = 50·I_r^(−1.8)
    ζ³  = (I_r^1.8 + 50)/(η_f·I_r^0.8 + 50)      （Δ 已消去，非独立参数）
    H_u = (D/2)(ζ − 1)tanφ′
    H_d = (D/2)(tanφ′ + ζ/cosφ′)
    φ′   Kulhawy–Mayne 反演（qc 代 qt，平滑 0.30 m，夹断 [25°,40°]）
    G_max= 1634·qc^0.25·σ′v0^0.375（Rix & Stokoe 1991/1992，q_c 与 σ′v0 取 kPa）
    G    = G_SCALE·G_max = 0.30·G_max（折减为孔扩张塑性区的操作刚度，见下）
    p′₀  = (1+2K₀)/3·σ′v(z_tip),  K₀ = 0.5

黏土窗口 Mo & Yu (2017)
-----------------------
    G₀ = (1+m)(1−2μ)·v·p′₀ / {2[1+(m−1)μ]κ},  m = 2（球形孔）
    A  = (lnR₀/ln r*)^(1/n)·M·p′₀/(2G₀)
       = (lnR₀/ln r*)^(1/n)·M(1+μ)κ/[3(1−2μ)v]      （p′₀ 约去）
    c  = (D/2)·[1 − exp(−A)]^(−1/3),  H_u = H_d = c − D/2
    ⚠ G₀ ∝ p′₀ ⇒ 窗口与深度/应力/q_c 无关，恒为常数倍 D；
      黏土侧「自适应」只剩场地级弹性常数，见 doc/ch3_s2_derivation.md §4.2。

参数口径（2026-11-10 参数讨论未决项，取文献典型值作演示）
------------------------------------------------------------
    G  = 0.30·1634·qc^0.25·σ′v0^0.375（砂，Rix & Stokoe 的 G_max 折减为操作刚度）
    μ = 0.30、v = 2.00、κ = 0.05（黏）
    R₀ = 1.01（近正常固结的数值正则化取值；严格 R₀=1 时 c 发散）
    M = 1.2、r* = 2、n = 2、m = 2、K₀ = 0.5
    α：黏土 α(D)=1−0.5·log10(D/36mm)、砂土 0.70（prop_kernel.alpha_for）
       参数依据与适用边界见 doc/ch3_s2_parameter_analysis.md

「other」为兼容别名，一律按砂土窗口处理（2026-11-20 起现行场地无 other：
   T&L2025 已明确归砂土、仍作演示不进汇总图；保留 other 仅为兼容旧调用）。

窗口函数约定：window_fn(z_tip) → (h_up, h_dn)（物理距离，m）；
入口参数一律取桩端深度处的值并在窗口内冻结（H4，保证算子线性）。
"""
from __future__ import annotations

import numpy as np

from . import prop_kernel as P
from . import prop_phi_cpt as PH

# ---------------------------------------------------------------- 常数
K0 = 0.5                     # 静止土压力系数：p′₀ = (1+2K₀)/3·σ′v
SMOOTH_WIN = 0.30            # φ′ 深度窗平滑（m）
MIN_COV = 0.8                # 窗口覆盖率下限（与验证脚本一致）

# ---- 砂土剪切模量：Rix & Stokoe (1991/1992) × 操作刚度折减 ----
#   G_max = 1634 · q_c^0.25 · σ′v0^0.375 （q_c、σ′v0 取 kPa ⇒ G 得 kPa）
#   G     = G_SCALE · G_max，G_SCALE = 0.30
#   ⚠ 折减依据（2026-11-11）：Rix & Stokoe 式给的是**小应变** G_max，而 Yang (2006)
#     的 I_r 是以操作（工作荷载）刚度标定的——孔扩张塑性区对应的是 10⁻³–10⁻² 量级
#     剪应变，G_op/G_max 典型 0.2–0.5。取 0.30 使三个砂土场地的 H_d 由 6.8–10.3 D
#     回到 4.4–6.9 D，与 Yang 建议区间（上 1.5–2.5 D、下 3.5–5.5 D）基本吻合。
#     G_SCALE 因此是**有物理含义的口径常数**，不是可标定拟合参数。
G_RIX_COEF = 1634.0
G_RIX_E_QC = 0.25
G_RIX_E_SV = 0.375
G_SCALE = 0.30
MU = 0.30                    # 黏：土骨架有效应力泊松比【待定 3.3】
V_SPEC = 2.00                # 黏：比容 v = 1+e【待定 3.3】
KAPPA = 0.05                 # 黏：e–ln p′ 回弹指数【待定 3.3】
R0 = 1.01                    # 黏：近 NC 数值正则化取值（2026-11-10 定）

DELTA_COEFF = 50.0           # Yang (2006) Δ = 50·I_r^(−1.8)
DELTA_EXP = -1.8
M_CSL = 1.2                  # CASM 临界状态应力比
R_STAR = 2.0                 # CASM r*
N_CASM = 2.0                 # CASM n
M_CAVITY = 2.0               # m = 2：球形孔扩张
A0 = 0.0                     # 初始等效孔半径（T = a³）


def g_from_cpt(qc_kpa, sv_kpa, scale=G_SCALE):
    """砂土小应变剪切模量 G（kPa），Rix & Stokoe (1991/1992)。

        G = scale · 1634 · q_c^0.25 · σ′v0^0.375

    参数均以 kPa 计；q_c、σ′v0 ≤ 0（地表、缺测）时按 1 kPa 兜底，避免 0^幂。
    scale = G_SCALE = 0.30，把 G_max 折减为操作刚度（见上方 G_SCALE 注释）；
    非标定拟合参数，改它只用于敏感性对照。
    """
    q = np.maximum(np.asarray(qc_kpa, float), 1.0)
    s = np.maximum(np.asarray(sv_kpa, float), 1.0)
    g = float(scale) * G_RIX_COEF * q ** G_RIX_E_QC * s ** G_RIX_E_SV
    return float(g) if np.ndim(g) == 0 else g


# ---------------------------------------------------------------- Yang (2006)
def delta_from_ir(ir):
    """Yang (2006) 塑性区平均体积应变 Δ = 50·I_r^(−1.8)（派生量，非独立参数）。"""
    return DELTA_COEFF * float(ir) ** DELTA_EXP


def yang_window(phi_deg, G_kpa, p0_kpa, D, delta=None):
    """Yang (2006) 桩端影响区窗口，返回 (H_u, H_d, ζ, I_r, Δ)。

    delta : 仅供对照复核的显式覆盖；默认 None ⇒ 由 I_r 按原文关系派生。
            ⚠ 正式口径不得把 Δ 当自由参数扫描。
    """
    ph = np.deg2rad(float(phi_deg))
    eta = 3.0 * np.cos(ph) / (3.0 - np.sin(ph))
    ir = float(G_kpa) / (float(p0_kpa) * np.tan(ph))
    d = delta_from_ir(ir) if delta is None else float(delta)
    zeta = ((1.0 + d) / (eta / ir + d)) ** (1.0 / 3.0)
    H_u = 0.5 * float(D) * (zeta - 1.0) * np.tan(ph)
    H_d = 0.5 * float(D) * (np.tan(ph) + zeta / np.cos(ph))
    return float(H_u), float(H_d), float(zeta), float(ir), float(d)


# ---------------------------------------------------------------- Mo & Yu (2017)
def g0_from_casm(p0_kpa, mu=MU, v=V_SPEC, kappa=KAPPA, m=M_CAVITY):
    """CASM 弹性关系给出初始剪切模量 G₀（kPa），不再经 s_u。

        G₀ = (1+m)(1−2μ)·v·p′₀ / {2[1+(m−1)μ]·κ}
        m = 2 ⇒ G₀ = 3(1−2μ)·v·p′₀ / [2(1+μ)·κ]
    """
    return ((1.0 + float(m)) * (1.0 - 2.0 * float(mu)) * float(v) * float(p0_kpa)
            / (2.0 * (1.0 + (float(m) - 1.0) * float(mu)) * float(kappa)))


def moyu_window(D, p0_kpa, G0_kpa, r0=R0, M=M_CSL, r_star=R_STAR,
                n=N_CASM, a0=A0):
    """弹塑性边界窗口，返回 (H_u, H_d, c/a)（上下对称）。"""
    a = 0.5 * float(D)
    arg = (np.log(float(r0)) / np.log(float(r_star))) ** (1.0 / float(n))
    expo = arg * float(M) * float(p0_kpa) / (2.0 * float(G0_kpa))
    denom = 1.0 - np.exp(-expo)
    if denom <= 1e-12:
        return np.nan, np.nan, np.inf
    T = a ** 3 - float(a0) ** 3
    c = (T / denom) ** (1.0 / 3.0)
    H = float(c) - a
    return H, H, float(c) / a


# ---------------------------------------------------------------- 应力入口
def sigma_v_default(z):
    """无场地重度/水位资料时的默认 σ′v（kPa）：γ′ = 17 kN/m³、无水位。"""
    return PH.sigma_v_eff(z, gamma_eff=PH.GAMMA_EFF_DRY)


def sigma_v_clay_lehane1994(z):
    """Lehane (1994)：γ = γ_sat = 18.5 kN/m³、zw = 1.0 m（源数据无重度/水位，假定）。"""
    return PH.sigma_v_eff(z, gamma=18.5, gamma_sat=18.5, zw=1.0)


def sigma_v_duffy2024(z):
    """Duffy et al. (2024) 极密实砂场地（Amaliahaven）：γ = 18 / γ_sat = 20 kN/m³、
    zw = 2.0 m（场地假定，同验证脚本）。"""
    return PH.sigma_v_eff(z, gamma=18.0, gamma_sat=20.0, zw=2.0)


def _sv_array(depth, sigma_v):
    """σ′v 接受 callable 或与 depth 等长的数组。"""
    z = np.asarray(depth, float)
    if callable(sigma_v):
        return np.asarray(sigma_v(z), float)
    return np.asarray(sigma_v, float)


# ---------------------------------------------------------------- 窗口函数工厂
def sand_window_fn(depth, qc, D, sigma_v, g_scale=G_SCALE, smooth=SMOOTH_WIN):
    """砂土窗口函数，返回 (window_fn, f_phi, phi_info)。

    f_phi / phi_info 供场地图的 φ′ 反演面板复用（避免重复反演）。
    """
    z = np.asarray(depth, float)
    q = np.asarray(qc, float)
    sv = _sv_array(z, sigma_v)
    f_phi, phi_info = PH.phi_interpolator(z, q, smooth_window=smooth, sigma_v=sv)

    def fn(z_tip):
        zt = float(z_tip)
        phi = f_phi(zt)
        qc_t = float(np.interp(zt, z, q)) * 1000.0          # MPa → kPa
        sv_t = float(np.interp(zt, z, sv))
        G = g_from_cpt(qc_t, sv_t, g_scale)                 # Rix & Stokoe
        p0 = (1.0 + 2.0 * K0) / 3.0 * sv_t
        H_u, H_d, _zeta, _ir, _d = yang_window(phi, G, p0, D)
        return H_u, H_d

    return fn, f_phi, phi_info


def clay_window_fn(D, depth, sigma_v, r0=R0, mu=MU, v=V_SPEC, kappa=KAPPA):
    """黏土窗口函数（H_u = H_d = c − D/2，与深度无关但保留 callable 接口）。

    ⚠ 应力入口必须先在**完整深度网格**上求值再按桩端深度插值：部分场地
      （如 Kou 2018）的 sigma_v_eff 用 cumsum 累加分层重度，对单点调用会
      得到错误值（恒为 clip 下限）。这与验证脚本的 np.interp 口径一致。
    """
    z = np.asarray(depth, float)
    sv = _sv_array(z, sigma_v)

    def fn(z_tip):
        sv_t = float(np.interp(float(z_tip), z, sv))
        p0 = (1.0 + 2.0 * K0) / 3.0 * sv_t
        G0 = g0_from_casm(p0, mu=mu, v=v, kappa=kappa)
        H_u, H_d, _c_a = moyu_window(D, p0, G0, r0=r0)
        return H_u, H_d

    return fn


def window_fn(soil, depth, qc, D, sigma_v, **kw):
    """按土性分发，返回 window_fn(z_tip) → (h_up, h_dn)。

    soil : "sand" / "clay" / "other"（other 为兼容别名，一律按 sand 处理）
    sigma_v : callable(z) 或与 depth 等长的数组；一律在完整网格上求值后插值。
    """
    if soil == "clay":
        sub = {k: kw[k] for k in ("r0", "mu", "v", "kappa") if k in kw}
        return clay_window_fn(D, depth, sigma_v, **sub)
    if soil in ("sand", "other"):
        sub = {k: kw[k] for k in ("g_scale", "smooth") if k in kw}
        return sand_window_fn(depth, qc, D, sigma_v, **sub)[0]
    raise ValueError("未知土性分类：%r（应为 sand/clay/other）" % soil)


# ---------------------------------------------------------------- 面向脚本的入口
def proposed_curves(depth, qc, D, soil, sigma_v, z_range=None, step=0.05,
                    alpha=None, min_cov=MIN_COV, **kw):
    """本文方法沿深度的 qp(z) 曲线，返回 (zz, qp)。供 3_apply 各场地图调用。

    alpha : None（默认）⇒ 按土性自动取 `P.alpha_for(soil, D)`：
            黏土 α_LCPC(D)，砂土/other 0.70；显式给数值时以传入值为准
            （供参数扫描、历史口径 α=0.70 对照使用）。
    """
    if alpha is None:
        alpha = P.alpha_for(soil, D)
    wf = window_fn(soil, depth, qc, D, sigma_v, **kw)
    return P.scan_qp_window(depth, qc, D, wf, alpha=alpha, z_range=z_range,
                            step=step, min_coverage=min_cov)


def proposed_at(depth, qc, z_tip, D, soil, sigma_v, alpha=None, **kw):
    """本文方法在指定桩端深度的单点预测（不依赖曲线插值，覆盖率不足时返回 nan）。

    alpha : None（默认）⇒ 按土性自动取 `P.alpha_for(soil, D)`，见 proposed_curves。
    """
    if alpha is None:
        alpha = P.alpha_for(soil, D)
    wf = window_fn(soil, depth, qc, D, sigma_v, **kw)
    h_u, h_d = wf(float(z_tip))
    qp, cov = P.predict_qp_window(depth, qc, float(z_tip), D, h_u, h_d,
                                  alpha=alpha, return_coverage=True)
    return float(qp) if cov >= MIN_COV and np.isfinite(qp) else float("nan")
