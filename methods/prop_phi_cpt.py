"""
methods/prop_phi_cpt.py — 由 CPT 反演内摩擦角 φ′，为本文核的尺度因子 χ 提供土性输入。

链条位置（2026-10-23 接入）
--------------------------
    qc 剖面 --Kulhawy & Mayne(1990)--> φ′(z) --prop_prandtl.chi_from_phi--> χ(z)
                                                        ↓
                                          a_eff = χ·D/2（核的下侧特征尺度）

反演公式（用户指定，Kulhawy & Mayne 1990）

    φ′ = 17.6 + 11 · log₁₀[ (q_t / p_a) / √(σ′ᵥ / p_a) ]

    p_a  = 100 kPa（大气压，q_t 与 σ′ᵥ 须同单位）
    q_t  = 修正锥尖阻力（kPa）
    σ′ᵥ  = 有效上覆压力（kPa）

三条必须交代的假设（写论文时要进正文）
------------------------------------
1. **q_t ≈ q_c**：Kulhawy-Mayne 原式用 q_t = q_c + (1−a)·u₂，本仓库数据集无孔压
   通道，一律以 q_c 代替。砂土中 u₂ ≈ 静水压力、修正量通常 < 5%，可接受；
   黏性土中该项不可忽略，结论需谨慎。
2. **σ′ᵥ 的取值依赖重度与水位**：多数数据集未给。本模块支持两种给法——
   直接给有效重度 γ′（`gamma_eff`），或给天然重度 + 水位（`gamma` / `gamma_sat` /
   `zw`）。σ′ᵥ 在 log 内开根号，**γ′ 差一倍只使 φ′ 差 11·log₁₀√2 ≈ 1.66°**，
   对 χ 的影响约 0.07，属次要不确定源（脚本里用两条 γ′ 画包络带量化）。
3. **φ′ 夹断于 [25°, 40°]**：χ 的几何定义域由 Prandtl 机构给出（见
   `prop_kernel.CHI_BOUNDS`），超出该区间 χ 无几何依据。极密砂反演常超 40°，
   必须夹断，夹断点在图中应显式标出。

⚠ 循环论证提醒（方法层面，非代码问题）
--------------------------------------
χ 经 φ′(q_c) 依赖被卷积的信号本身，与废弃的旧 λ 体系（ρ 由 q_c 定）同源。
缓解办法：**φ′ 取桩端深度处的值（而非窗口内平均）**，并用深度窗平滑抑制
逐点抖动；层内 χ 仍为常数，算子保持线性。论文表述应收敛为"分层自适应"。
"""
from __future__ import annotations

import numpy as np

from . import prop_prandtl as _pr
from .prop_kernel import chi_from_phi

# ---- 常数 ----
PA_KPA = 100.0            # 大气压 p_a（kPa）
PHI_CLIP = (25.0, 40.0)   # χ 几何定义域对应的 φ′ 区间（= prop_kernel.CHI_BOUNDS 的逆）
GAMMA_W = 9.81            # 水的重度（kN/m³）
GAMMA_EFF_DRY = 17.0      # 无水位信息时的默认有效重度（砂，地下水位以上）
GAMMA_EFF_SAT = 9.0       # 饱和砂的有效重度（用于敏感性包络）
SIGMA_FLOOR = 1.0         # σ′ᵥ 下限（kPa），避免 log(0)


def sigma_v_eff(z, gamma_eff=GAMMA_EFF_DRY, zw=None, gamma=GAMMA_EFF_DRY,
                gamma_sat=19.0, gamma_w=GAMMA_W):
    """有效上覆压力 σ′ᵥ(z)，单位 kPa。

    两种给法（二选一）：
    * `zw=None`：直接用有效重度，σ′ᵥ = γ′·z；
    * `zw=<水位深度>`：按天然重度算总应力再扣孔压，
      z ≤ zw 段 σᵥ = γ·z；z > zw 段 σᵥ = γ·zw + γ_sat·(z−zw)，u = γ_w·(z−zw)。
    """
    z = np.asarray(z, dtype=float)
    if zw is None:
        sig = gamma_eff * z
    else:
        sig_v = np.where(z <= zw, gamma * z,
                         gamma * zw + gamma_sat * (z - zw))
        u = np.where(z <= zw, 0.0, gamma_w * (z - zw))
        sig = sig_v - u
    return np.clip(sig, SIGMA_FLOOR, None)


def phi_kulhawy_mayne(qt_kpa, sigma_v_eff_kpa, pa=PA_KPA, clip=True):
    """Kulhawy & Mayne (1990) 反演 φ′（度）。

    qt_kpa : 锥尖阻力（kPa）。无孔压数据时用 q_c 代替（见模块 docstring 假设 1）。
    sigma_v_eff_kpa : 有效上覆压力（kPa）。
    clip   : True 时夹断于 PHI_CLIP（默认；χ 的几何定义域要求）。
    """
    qt = np.asarray(qt_kpa, dtype=float)
    sv = np.asarray(sigma_v_eff_kpa, dtype=float)
    phi = 17.6 + 11.0 * np.log10((qt / pa) / np.sqrt(sv / pa))
    return np.clip(phi, *PHI_CLIP) if clip else phi


def _moving_average(z, y, window):
    """按**深度窗**（m）滑动平均，适用于不等间距采样。"""
    if window is None or window <= 0:
        return np.asarray(y, dtype=float)
    half = float(window) / 2.0
    lo = np.searchsorted(z, z - half, side="left")
    hi = np.searchsorted(z, z + half, side="right")
    return np.array([np.mean(y[a:b]) for a, b in zip(lo, hi)])


def phi_from_cpt(depth, qc_mpa, smooth_window=0.30, clip=True,
                 sigma_v=None, **sigma_kw):
    """由 qc 剖面反演 φ′(z)。

    参数
    ----
    depth, qc_mpa : CPT 深度（m）与锥尖阻力（MPa）。
    smooth_window : φ′ 的深度窗平滑宽度（m）。qc 逐点噪声会经 log 放大成 χ 的
                    抖动，进而让核窗口长度逐点跳变，故默认平滑 0.30 m。
                    传 None 则不平滑。⚠ 单位须与 depth 一致：离心机数据用模型
                    尺度（mm 级）时应相应改小，如 depth 为 z/B·B 时取 ~2B。
    clip          : 是否夹断于 PHI_CLIP。
    sigma_v       : 直接给定 σ′ᵥ 数组（kPa）。用于数据自带 σ′ᵥ 的情形
                    （如离心机 CPT 数据集给出逐点 σ′ᵥ）。给定时忽略 sigma_kw。
    **sigma_kw    : 传给 sigma_v_eff（gamma_eff / zw / gamma / gamma_sat）。
                    离心机数据可传 `gamma_eff = γ′·N_g`（原型应力，kN/m³），
                    depth 用模型尺度，二者相乘即得原型 σ′ᵥ。

    返回 (z, phi_raw, phi)：排序后的深度、未夹断 φ′、夹断（并平滑）后的 φ′。
    """
    z = np.asarray(depth, dtype=float)
    q = np.asarray(qc_mpa, dtype=float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    idx = np.argsort(z)
    z, q = z[idx], q[idx]

    if sigma_v is not None:
        sv = np.real(np.asarray(sigma_v, dtype=float)).ravel()
        if sv.size != z.size:                     # 长度不齐时按最短截断
            n = min(sv.size, z.size)
            z, q, sv = z[:n], q[:n], sv[:n]
        sv = np.where(np.isfinite(sv), sv, np.nan)
        ok = np.isfinite(sv)
        z, q, sv = z[ok], q[ok], sv[ok]
        sv = np.clip(sv, SIGMA_FLOOR, None)
    else:
        sv = sigma_v_eff(z, **sigma_kw)

    phi_raw = phi_kulhawy_mayne(q * 1000.0, sv, clip=False)
    phi = np.clip(phi_raw, *PHI_CLIP) if clip else phi_raw.copy()
    phi = _moving_average(z, phi, smooth_window)
    return z, phi_raw, phi


def chi_profile(depth, qc_mpa, smooth_window=0.30, sigma_v=None, **sigma_kw):
    """由 qc 剖面给 χ(z)（已夹断于 CHI_BOUNDS）。

    返回 (z, phi, chi)。
    """
    z, _raw, phi = phi_from_cpt(depth, qc_mpa, smooth_window=smooth_window,
                                sigma_v=sigma_v, **sigma_kw)
    chi = np.array([chi_from_phi(p) for p in phi])
    return z, phi, chi


def chi_interpolator(depth, qc_mpa, smooth_window=0.30, **sigma_kw):
    """返回按桩端深度取 χ 的插值函数 f(z_tip) → χ。

    φ′ 取**桩端所在深度**的土性（而非窗口内平均）：破坏区尺度由桩端处土的
    强度决定，且这样可把"χ 依赖 q_c"限制在单点取值上，层内仍为常数。
    """
    z, phi, chi = chi_profile(depth, qc_mpa, smooth_window=smooth_window,
                              **sigma_kw)
    z_min, z_max = float(z.min()), float(z.max())

    def f(z_tip):
        zt = float(np.clip(float(z_tip), z_min, z_max))
        return float(np.interp(zt, z, chi))

    return f, {"z": z, "phi": phi, "chi": chi}


def phi_clip_report(phi_raw):
    """返回 (低于下限的占比, 高于上限的占比)，用于量化夹断影响。"""
    p = np.asarray(phi_raw, dtype=float)
    return (float(np.mean(p < PHI_CLIP[0])), float(np.mean(p > PHI_CLIP[1])))
