"""
methods/m01_literature/de_beer.py — De Beer 五步逐层修正法（比利时）。

**与另外三个平均技术的根本区别：本方法自带尺度折减，输出直接是 q_b，
不再乘折减系数 α**——误乘 α 会造成二次折减。

五步
----
    Step 1  浅层破坏面修正：q_p = q_c / exp[2(β_c − β_p)·tanφ]
            β_c、β_p 分别按 z/d_cone 与 z/D 由 De Beer 式 60 反算
    Step 2  应力水平修正：A = (1 + γ·h'_crit/2p_o)/(1 + γ·h_crit/2p_o)，
            且 A·q_p 不超过 q_c；h'_crit = h_crit·(D/d_cone)
    Step 3  弱 → 强过渡（自上而下）：q_p,j+1 = q_p,j + [A·q_p − q_p,j]·(d/D)
    Step 4  强 → 弱过渡（自下而上）：系数 1（De Beer）或 2（Van Impe）
    Step 5  取 [z, z+D] 平均，且不超过该处 q_p,q+1

其中 φ 由 V_bd = q_c/σ'_v 经 De Beer 式 22/23 反算（上限 45°）。
尺度：以**桩径 D** 为单位。

需要有效上覆应力 σ'_v：可由 γ_dry / γ_wet / 水位估算，或直接传入
sigma_v_eff / gamma_eff 覆盖。默认取 groundhog 的比利时实践值
（γ_dry 15.696、γ_wet 19.62 kN/m3，水位在地表，γ′ = 9.81）。

代码来源：groundhog（snakesonabrain/groundhog，作者 Bruno Stuyts）
`groundhog/deepfoundations/axialcapacity/debeer.py::DeBeerCalculation
.calculate_base_resistance_standard_diameter`（L312-413）。
本文件只抽取 q_b 算法，接口改为数组式，未引入 groundhog 依赖。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from ..m00_format.utils import DC_STANDARD, sort_xy

__all__ = ["de_beer_profile", "de_beer_qb"]

# groundhog 默认值（比利时实践）
GAMMA_DRY_DEFAULT = 15.696
GAMMA_WET_DEFAULT = 19.62
GAMMA_WATER = 9.81


def _phi_interp():
    """De Beer 式 22/23：由 V_bd = q_c/p_o 反算内摩擦角 φ（rad）。"""
    phi = np.linspace(np.deg2rad(0.01), np.deg2rad(50.0), 250)
    v_bd = 1.3 * np.exp(2.0 * np.pi * np.tan(phi)) * \
        (np.tan(0.25 * np.pi + 0.5 * phi) ** 2)
    return phi, v_bd


def _phi_from_vbd(v_bd):
    """线性插值反算 φ（deg）。超上限取 45°（groundhog 的兜底约定）。"""
    phi_grid, v_grid = _phi_interp()
    v_bd = np.clip(np.asarray(v_bd, dtype=float), v_grid[0], v_grid[-1])
    out = np.interp(v_bd, v_grid, np.rad2deg(phi_grid))
    out = np.where(np.asarray(v_bd) >= v_grid[-1], 45.0, out)
    return out


def _beta_opt(hd, phi_rad):
    """De Beer 式 60：由 h/d（或 h/D）求破坏面角 β。"""
    def f(beta):
        return ((np.tan(0.25 * np.pi + 0.5 * phi_rad) *
                 np.exp(0.5 * np.pi * np.tan(phi_rad)) *
                 np.sin(beta) *
                 np.exp(beta * np.tan(phi_rad))) /
                (1.0 + np.sin(2.0 * phi_rad))) - hd
    try:
        if f(0.0) >= 0.0:          # hd 过小，根在 0 附近
            return 0.0
        if f(0.5 * np.pi) <= 0.0:  # hd 过大，取上界
            return 0.5 * np.pi
        return brentq(f, 0.0, 0.5 * np.pi, xtol=1e-8)
    except (ValueError, RuntimeError):
        return 0.5 * np.pi


def _sigma_v_eff(z, gamma_dry, gamma_wet, water_level, gamma_eff=None):
    """有效上覆应力 σ'v(z) [kPa]。gamma_eff 给定时直接按它积分。"""
    if gamma_eff is not None:
        g = np.broadcast_to(np.asarray(gamma_eff, dtype=float), z.shape).copy()
    else:
        g = np.where(z <= water_level, gamma_dry, gamma_wet - GAMMA_WATER)
    dz = np.diff(z, prepend=z[0])       # 首元素 0 → σ'v 自 0 起算
    return np.cumsum(g * dz)


def de_beer_profile(depth, qc, D, spacing=0.2, hcrit=0.2,
                    gamma_dry=GAMMA_DRY_DEFAULT, gamma_wet=GAMMA_WET_DEFAULT,
                    water_level=0.0, sigma_v_eff=None, gamma_eff=None,
                    gamma_step2=None,
                    vanimpecorrection=False, diameter_cone=DC_STANDARD,
                    diameter_rule="multiple", z_range=None):
    """De Beer 法整条剖面的桩端阻力 q_b(z) [MPa]（已含折减，不再乘 α）。

    参数
    ----
    depth, qc : CPT 剖面（depth 自地表起算向下为正，qc 单位 MPa）
    D         : 桩径 [m]
    spacing   : 重采样网格（默认 0.2 m，对应比利时机械锥）
    hcrit     : 临界高度 [m]（默认 0.2）
    sigma_v_eff : 有效上覆应力数组 [kPa]，与 depth 等长；给定时优先使用
    gamma_eff   : 有效重度数组/标量 [kN/m3]；给定时按它积分 σ'v
                  二者都不给时按 gamma_dry / gamma_wet / water_level 估算
    gamma_step2 : Step 2 应力修正用的重度 [kN/m3]（水位以下应为有效重度）；
                  默认 gamma_wet − 9.81
    vanimpecorrection : True 时 Step 4 用系数 2（Van Impe 修正）
    diameter_rule : D 不是 0.2 的倍数时的插值策略
        "multiple"（默认）在 floor/ceil 到 0.2 的两个标准直径间线性插值
        "groundhog" 复现 groundhog 原式的 D ∓ (D mod 0.2)
        "none"      不做插值，直接按给定 D 计算
    z_range   : 返回深度区间 (lo, hi)，默认整条

    返回 (z_grid, qb)：重采样后的深度与单位桩端阻力 [MPa]。
    """
    z_raw, q_raw = sort_xy(depth, qc)
    if z_raw.size < 3:
        return z_raw, np.full_like(z_raw, np.nan)

    # 重采样到机械锥网格（默认 0.2 m）
    z = np.arange(z_raw.min(), z_raw.max() + 1e-9, spacing)
    q = np.interp(z, z_raw, q_raw)
    q = np.maximum(q, 0.0)

    # 有效上覆应力
    if sigma_v_eff is not None:
        po = np.interp(z, z_raw, np.asarray(sigma_v_eff, dtype=float))
    else:
        po = _sigma_v_eff(z, gamma_dry, gamma_wet, water_level, gamma_eff)
    po = np.maximum(po, 1.0)                      # 避免除零

    # φ 由 q_c/σ'v 反算
    v_bd = 1000.0 * q / po
    phi_deg = _phi_from_vbd(v_bd)
    phi = np.deg2rad(phi_deg)

    def one_diameter(dp):
        # Step 1：破坏面修正（锥 β_c 与桩 β_p）
        hd_c, hd_p = z / diameter_cone, z / dp
        beta_c = np.array([_beta_opt(h, p) for h, p in zip(hd_c, phi)])
        beta_p = np.array([_beta_opt(h, p) for h, p in zip(hd_p, phi)])
        qp1 = q / np.exp(2.0 * (beta_c - beta_p) * np.tan(phi))

        # Step 2：应力水平修正
        g2 = (gamma_wet - GAMMA_WATER) if gamma_step2 is None else gamma_step2
        h_prime = hcrit * (dp / diameter_cone)
        A = (1.0 + g2 * h_prime / (2.0 * po)) / (1.0 + g2 * hcrit / (2.0 * po))
        qpA = np.minimum(A * qp1, q)

        # Step 3：弱 → 强（自上而下）
        k = diameter_cone / dp
        qd = np.empty_like(qpA)
        qd[0] = 0.0
        for i in range(1, qpA.size):
            qd[i] = min(qpA[i], qd[i - 1] + (qpA[i] - qd[i - 1]) * k)

        # Step 4：强 → 弱（自下而上）
        c = 2.0 if vanimpecorrection else 1.0
        qu = np.empty_like(qd)
        qu[-1] = qd[-1]
        for i in range(1, qd.size):
            j = qd.size - 1 - i
            qu[j] = min(qd[j], qu[j + 1] + c * (qd[j] - qu[j + 1]) * k)

        # Step 5：取 1D 以下均值，且不超过本点
        qb = np.empty_like(qu)
        for i in range(z.size):
            m = (z >= z[i]) & (z <= z[i] + dp)
            qb[i] = min(qu[i], float(np.nanmean(qu[m])) if m.sum() else qu[i])
        return qb

    if abs(D % 0.2) < 1e-9 or diameter_rule == "none":
        zg, qb = z, one_diameter(D)
    elif diameter_rule == "groundhog":
        d1 = np.round(D - (D % 0.2), 1)
        d2 = np.round(D + (D % 0.2), 1)
        d1, d2 = max(d1, 0.2), max(d2, 0.2)
        if abs(d2 - d1) < 1e-9:
            zg, qb = z, one_diameter(d1)
        else:
            qb1, qb2 = one_diameter(d1), one_diameter(d2)
            w = (D - d1) / (d2 - d1)
            zg, qb = z, qb1 + (qb2 - qb1) * w
    else:  # "multiple"：floor / ceil 到 0.2 的整数倍（数学上才是"标准直径"）
        d1 = np.floor(D / 0.2) * 0.2
        d2 = np.ceil(D / 0.2) * 0.2
        d1, d2 = max(d1, 0.2), max(d2, 0.2)
        if abs(d2 - d1) < 1e-9:
            zg, qb = z, one_diameter(d1)
        else:
            qb1, qb2 = one_diameter(d1), one_diameter(d2)
            w = (D - d1) / (d2 - d1)
            zg, qb = z, qb1 + (qb2 - qb1) * w

    if z_range is not None:
        lo, hi = z_range
        m = (zg >= lo) & (zg <= hi)
        return zg[m], qb[m]
    return zg, qb


def de_beer_qb(depth, qc, z_tip, D, **kw):
    """De Beer 法在 z_tip 处的单位桩端阻力 q_b [MPa]（已含折减，勿再乘 α）。"""
    z, qb = de_beer_profile(depth, qc, D, **kw)
    if z.size == 0:
        return np.nan
    return float(np.interp(z_tip, z, qb))
