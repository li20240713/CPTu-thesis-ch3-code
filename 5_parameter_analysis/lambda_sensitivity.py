"""
lambda_sensitivity.py — 非对称系数 λ 的敏感性分析。

本文方法有两个参数：
    ρ  —— 由地层性质决定（层间锥尖阻力比），不可人为调整
    λ  —— 由 λ = A·tanh(B(ρ−1)) 给出，可调的只有超参 A / B / b
λ 的作用位置（见 methods/proposed.py）：
    d_s = d0(1 − b·λ)（桩尖以上，sensing）
    d_d = d0(1 + b·λ)（桩尖以下，developing）
    ⇒ d_s + d_d = 2·d0，与 λ 无关 —— **λ 只控制上下分配，不控制窗口总宽**
    窗口总尺度由 d0 = (z50 + 5)/3.5 控制，z50 = z50(ρ) 同样由 ρ 决定。

本脚本做两件事：
    ① λ 效应曲线：d_d/d_s(λ)、核质心 z_c(λ)、上方贡献占比 Φ(λ)   → Fig09a
    ② 沿深度敏感带：在真实 ρ(z) 剖面上逐点平移 λ(ρ)±δ，
       看 q_m 的相对变化沿深度如何分布（Lehane 黏土 / Zhang）      → Fig09b

输出：2Output/03_参数敏感性/
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from methods.plot_style import (set_style, apply_base_style, label_panel,
                                save, PALETTE)
import methods.proposed_legacy as P
from methods.utils import convolve_profile, DC_STANDARD
import paths

set_style()

# ==================== 常量 ====================
ASYM_B = P.ASYM_B                       # 半窗幅度系数 b（d_s/d_d = d0(1∓bλ)）
LAM_GRID = np.linspace(-1.3, 1.3, 261)  # 扫描范围 = |λ| ≤ A = 1.3
DELTA_LAM = 0.2                         # ② 的 λ 平移量 δ
HALF_WINDOW_DC = 15.0                   # 单边窗口 ±15 d_c ≈ ±0.54 m
ZP = np.linspace(-15.0, 15.0, 3001)     # 归一化深度网格（单位 d_c）
OUT_DIR = "03_参数敏感性"

C_MAIN = PALETTE["navy"]
C_ALT = PALETTE["teal"]
C_GREY = PALETTE["grey"]
C_ACC = PALETTE["amber"]


# ==================== ① λ 效应曲线 ====================
def lambda_effect():
    """扫描 λ，返回 (d_d/d_s, 核质心 z_c, 上方贡献占比 Φ)。"""
    dd_ds = (1.0 + ASYM_B * LAM_GRID) / (1.0 - ASYM_B * LAM_GRID)
    z_c = np.full(LAM_GRID.shape, np.nan)
    phi = np.full(LAM_GRID.shape, np.nan)

    for i, lam in enumerate(LAM_GRID):
        # ρ ≡ 1（均匀土）：此时自然 λ(ρ)=0，显式扫 λ 即"假设 λ 可独立设定"
        w = P.proposed_kernel(ZP, np.ones_like(ZP), lam=lam,
                              normalize="integral")
        s = float(np.sum(w))
        if s <= 1e-12:
            continue
        z_c[i] = float(np.sum(ZP * w) / s)
        phi[i] = float(np.sum(w[ZP < 0.0]) / s)
    return dd_ds, z_c, phi


def plot_lambda_effect(dd_ds, z_c, phi):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))

    spec = [
        (axes[0], dd_ds, r"$d_d/d_s$", "上下半窗之比"),
        (axes[1], z_c, r"$z_c\ (d_c)$", "核质心位置"),
        (axes[2], phi, r"$\Phi$", "上方贡献占比"),
    ]

    for ax, y, ylab, title in spec:
        ax.plot(LAM_GRID, y, color=C_MAIN, lw=1.5)
        ax.axvline(0.0, color=C_GREY, lw=1.0, ls=":")
        ax.plot(0.0, np.interp(0.0, LAM_GRID, y), marker="o", ms=6,
                mfc="none", mec=C_ACC, mew=1.5)
        apply_base_style(ax, xlabel=r"$\lambda$", ylabel=ylab,
                         title=title, invert_y=False, add_tip_label=False)
        ax.set_xlim(-1.3, 1.3)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    # (a) 叠加 Hammer (2022) 报道的 d_d/d_s 经验区间 [1, 6]
    ax = axes[0]
    ax.axhline(1.0, color=C_GREY, lw=1.0, ls="--")
    ax.axhline(6.0, color=C_ACC, lw=1.2, ls="--")
    ax.text(1.28, 6.0, "Hammer 上界 6", fontsize=9, fontname="SimSun",
            ha="right", va="bottom", color=C_ACC)
    ax.text(1.28, 1.0, "对称 1", fontsize=9, fontname="SimSun",
            ha="right", va="bottom", color=C_GREY)
    ax.set_ylim(0.0, 7.0)
    ax.set_yticks([0, 2, 5, 7])

    axes[1].set_ylim(-1.5, 1.5)
    axes[1].set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    axes[2].set_ylim(0.15, 0.65)
    axes[2].set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])

    for ax, tag in zip(axes, ["(a)", "(b)", "(c)"]):
        label_panel(ax, tag, loc="tl")

    save(fig, paths.output(OUT_DIR, "Fig09a_lambda_effect.svg"))
    plt.close(fig)


# ==================== 数据加载 ====================
def load_lehane():
    """Lehane (1994) 黏土场地：返回 (z, qc)，单位 kPa。"""
    df = pd.read_excel(paths.data("Lehane_1994", "Lehane1994.xlsx"))
    d = df[["depth3", "qc"]].dropna().sort_values("depth3")
    return d["depth3"].values, d["qc"].values


def load_zhang():
    """Zhang (2020)：返回 (z, qc)，单位 MPa。"""
    df = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    d = df[["depth_m_1", "qc_Mpa"]].dropna().sort_values("depth_m_1")
    return d["depth_m_1"].values, d["qc_Mpa"].values


# ==================== ② 沿深度敏感带 ====================
def depth_sensitivity(z, qc, tag):
    """在真实剖面上逐点平移 λ。

    返回 (z, qm0, S, lam_repr)：
        qm0      —— 基准（逐点 λ(ρ)）的代表值
        S        —— λ 平移 ±δ 引起的 q_m 相对变化（%），即敏感带
        lam_repr —— 每个深度点的代表 λ（窗口内逐点 λ 的均值）
    """
    kw = dict(method="proposed", half_width_dc=HALF_WINDOW_DC)
    z0, qm0, lam_r = convolve_profile(z, qc, smooth=(11, 2), return_lam=True, **kw)
    _, qm_p, _ = convolve_profile(z, qc, lam_shift=+DELTA_LAM,
                                  smooth=(11, 2), return_lam=True, **kw)
    _, qm_m, _ = convolve_profile(z, qc, lam_shift=-DELTA_LAM,
                                  smooth=(11, 2), return_lam=True, **kw)

    with np.errstate(divide="ignore", invalid="ignore"):
        S = (qm_p - qm_m) / (2.0 * np.abs(qm0)) * 100.0
    ok = np.isfinite(S) & np.isfinite(qm0) & (np.abs(qm0) > 1e-9)

    pd.DataFrame({
        "depth_m": z0, "qm_base": qm0, "qm_lam_plus": qm_p,
        "qm_lam_minus": qm_m, "sensitivity_pct": S, "lambda_repr": lam_r,
    }).to_csv(paths.output(OUT_DIR, f"lambda_sensitivity_{tag}.csv"),
              index=False, encoding="utf-8-sig")
    return z0[ok], S[ok], lam_r[ok]


def plot_depth_sensitivity(cases):
    """cases: [(z, S, lam, 标题, 文件名)] → 每个场地一张面板。"""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.2))
    tags = ["(a)", "(b)"]

    for ax, (z, S, lam_r, title) in zip(axes, cases):
        ax.plot(S, z, color=C_MAIN, lw=1.5,
                label=r"$\Delta q_m/q_m$")
        ax.axvline(0.0, color=C_GREY, lw=1.0, ls=":")
        ax.fill_betweenx(z, 0.0, S, color=C_MAIN, alpha=0.12)

        ax2 = ax.twiny()
        ax2.plot(lam_r, z, color=C_ACC, lw=1.2, ls="--",
                 label=r"$\lambda(\rho)$")
        lam_max = float(np.nanmax(np.abs(lam_r))) if lam_r.size else 1.0
        ax2.set_xlim(-1.35, 1.35)
        ax2.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax2.tick_params(axis="x", which="major", labelsize=10, pad=4,
                        direction="in", width=1.0, length=4)
        for lbl in ax2.get_xticklabels():
            lbl.set_fontname("Times New Roman")
        ax2.set_xlabel(r"$\lambda(\rho)$", fontsize=11, labelpad=6)

        s_max = float(np.nanmax(np.abs(S))) if S.size else 1.0
        s_lim = float(np.ceil(max(s_max, 1e-6) * 10) / 10)
        ax.set_xlim(-s_lim, s_lim)
        ax.set_xticks(np.linspace(-s_lim, s_lim, 5))
        ax.set_ylim(float(np.nanmax(z)), float(np.nanmin(z)))

        apply_base_style(ax, xlabel=r"$\Delta q_m/q_m$ $(\%)$",
                         ylabel=r"$z$ $(\mathrm{m})$", title=title,
                         invert_y=False, add_tip_label=False)
        for spine in ax2.spines.values():
            spine.set_linewidth(1.0)

    for ax, tag in zip(axes, tags):
        label_panel(ax, tag, loc="tl")

    save(fig, paths.output(OUT_DIR, "Fig09b_lambda_depth_sensitivity.svg"))
    plt.close(fig)


# ==================== 主程序 ====================
def main():
    print("[λ 分析] ① 效应曲线 ...")
    dd_ds, z_c, phi = lambda_effect()
    plot_lambda_effect(dd_ds, z_c, phi)
    pd.DataFrame({"lambda": LAM_GRID, "dd_over_ds": dd_ds,
                  "kernel_centroid_dc": z_c, "phi_upper": phi}
                 ).to_csv(paths.output(OUT_DIR, "lambda_effect.csv"),
                          index=False, encoding="utf-8-sig")
    print(f"  d_d/d_s: λ=-1.3 → {dd_ds[0]:.2f} | λ=0 → "
          f"{np.interp(0.0, LAM_GRID, dd_ds):.2f} | λ=+1.3 → {dd_ds[-1]:.2f}")
    print(f"  核质心: λ=+1.3 → {z_c[-1]:+.2f} d_c | λ=-1.3 → {z_c[0]:+.2f} d_c")
    print(f"  上方占比 Φ: λ=-1.3 → {phi[0]:.3f} | λ=+1.3 → {phi[-1]:.3f}")

    print("[λ 分析] ② 沿深度敏感带 ...")
    cases = []
    for tag, loader in [("lehane", load_lehane), ("zhang", load_zhang)]:
        z_raw, qc_raw = loader()
        z, S, lam_r = depth_sensitivity(z_raw, qc_raw, tag)
        name = "Lehane 黏土" if tag == "lehane" else "Zhang"
        cases.append((z, S, lam_r, name))
        print(f"  [{tag}] |Δqm/qm| 均值 {np.nanmean(np.abs(S)):.2f}%  "
              f"最大 {np.nanmax(np.abs(S)):.2f}%  "
              f"代表 λ 区间 [{np.nanmin(lam_r):+.2f}, {np.nanmax(lam_r):+.2f}]")
    plot_depth_sensitivity(cases)


if __name__ == "__main__":
    main()
