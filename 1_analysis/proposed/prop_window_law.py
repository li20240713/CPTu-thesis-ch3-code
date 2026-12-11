"""
1_analysis/prop_window_law.py — 卷积窗口随土性的变化律（砂 Yang 2006 / 黏 Mo & Yu 2017）。

feat/cavity-expansion-window（2026-11-10 新建；2026-11-11 拆为两张图）
---------------------------------------------------------------------
本文方法把「核」与「窗口」解耦后，土性只通过窗口进入（核见 prop_kernel_shape.py）：

    砂土（式 3-10、3-11，圆柱孔扩张，上下不对称）
        H_u = (D/2)(ζ − 1)tanφ′
        H_d = (D/2)(tanφ′ + ζ/cosφ′)
        ζ = [(I_r^1.8 + 50)/(η_f·I_r^0.8 + 50)]^(1/3)，I_r = G/(p′₀·tanφ′)

    黏土（式 3-15，球形孔扩张，对称）
        H_u = H_d = c − D/2，c = a[1 − exp(−A)]^(−1/3)
        G₀ ∝ p′₀ ⇒ A 与 p′₀ 无关 ⇒ H/D 为常数（与深度、应力、q_c 全无关）

两张图
------
    图 3-2a  Fig_prop_window_law_sand   砂土两联：(a) p′₀ = 50 kPa、(b) p′₀ = 200 kPa。
             每个面板两条曲线（H_d 虚线、H_u 实线）+ Yang (2006) 建议区间 + 三场地实测点；
             p′₀ 不占图例，写在面板右上角。上下恒不对称（H_d/H_u ≈ 2.3），
             φ′ 影响远小于 I_r（即 G/p′₀）。
    图 3-2b  Fig_prop_window_law_clay   黏土单幅：H/D 随 μ，κ = 0.02/0.05/0.10 三条
             绿色虚线（渐变深浅区分）；常数倍 D 的"常数"由 CASM 弹性常数决定。

产物
----
    5_Output/02_proposed_kernel/Fig_prop_window_law_sand.svg   （图 3-2a，两联）
    5_Output/02_proposed_kernel/Fig_prop_window_law_clay.svg   （图 3-2b，单幅）
    0_Data/generated/method_geometry/window_table.csv     （窗口数值表，正文 §5 用）

运行
----
    python 1_analysis/prop_window_law.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import paths
from methods import plot_style as ps
from methods import prop_kernel as P
from methods import prop_window as W

OUT_SAND = paths.output("02_proposed_kernel", "Fig_prop_window_law_sand.svg")
OUT_CLAY = paths.output("02_proposed_kernel", "Fig_prop_window_law_clay.svg")
OUT_CSV = paths.generated("method_geometry", "window_table.csv")
SAND_CSV = paths.result("Yang2006", "yang2006_sand_metrics.csv")

PHI = np.linspace(25.0, 40.0, 151)
P0_LEVELS = (50.0, 200.0)        # 浅 / 深桩端两档（kPa）
QC_MPA = 10.0                    # 作图统一取 q_c = 10 MPa
SV0_REF = 170.0                  # 参考 σ′v0（kPa，≈ z=10 m、γ′=17 kN/m³），仅用于控制台打印
# G 由 Rix & Stokoe (1991/1992) 给 G_max = 1634·q_c^0.25·σ′v0^0.375，
# 再乘 G_SCALE = 0.30 折减为操作刚度（W.g_from_cpt 已内置折减）；
# 每个 p′₀ 档按其对应 σ′v0 反算 G，见 _g_for_p0
D_REF = 0.40                     # 作图参考桩径（H/D 与 D 无关，仅用于算例）
MU = np.linspace(0.15, 0.45, 121)
KAPPA_LEVELS = (0.02, 0.05, 0.10)

# Yang (2006) 对洁净砂的建议区间（上 1.5–2.5D、下 3.5–5.5D）
BAND_UP = (1.5, 2.5)
BAND_DN = (3.5, 5.5)

# 砂土两档应力各用一种主色，曲线类型由实/虚线区分
SAND_COLOUR = {50.0: "#E64A19", 200.0: ps.PALETTE["navy"]}

# 黏土 κ 族用绿色渐变（浅 → 深），全部虚线
KAPPA_GREENS = {0.02: "#A5D6A7", 0.05: "#4CAF50", 0.10: "#1B5E20"}


def g_for_p0(p0):
    """由 p′₀ 反算 σ′v0 = 3p′₀/(1+2K₀)，再按 Rix & Stokoe 给 G（kPa）。

    这样两个应力档面板既变 p′₀、也按其真实围压变 G，物理自洽；
    由于 G ∝ σ′v0^0.375 而 p′₀ ∝ σ′v0，I_r = G/(p′₀tanφ′) ∝ σ′v0^(−0.625)，
    深部窗口仍更窄（趋势与固定 G 时一致）。
    """
    sv0 = 3.0 * float(p0) / (1.0 + 2.0 * W.K0)
    return W.g_from_cpt(QC_MPA * 1000.0, sv0)


def sand_curves(p0, G):
    """给定 p′₀ 与 G，返回 (φ′, H_u/D, H_d/D, ζ, I_r)。"""
    hu, hd, ze, ir = [], [], [], []
    for phi in PHI:
        a, b, z, i, _ = W.yang_window(phi, G, p0, D_REF)
        hu.append(a / D_REF)
        hd.append(b / D_REF)
        ze.append(z)
        ir.append(i)
    return np.array(hu), np.array(hd), np.array(ze), np.array(ir)


def clay_curve(mu, kappa, v=W.V_SPEC, r0=W.R0, p0=113.0):
    """给定 μ、κ，返回 H/D（p′₀ 与深度无关，取算例值即可）。"""
    G0 = W.g0_from_casm(p0, mu=mu, v=v, kappa=kappa)
    h, _h2, _ca = W.moyu_window(D_REF, p0, G0, r0=r0)
    return h / D_REF


# --------------------------------------------------------------- 砂土面板
def sand_panel(ax, p0, sites, tag, show_site_legend=True, legend_loc="upper left"):
    """单个 p′₀ 档的砂土窗口律；p′₀ 写右上角，不占图例。"""
    G = g_for_p0(p0)                  # Rix & Stokoe：随该档围压变化
    colour = SAND_COLOUR[p0]
    hu, hd, _ze, _ir = sand_curves(p0, G)

    ax.axhspan(*BAND_UP, color=ps.PALETTE["grey"], alpha=0.09, lw=0, zorder=0)
    ax.axhspan(*BAND_DN, color=ps.PALETTE["grey"], alpha=0.09, lw=0, zorder=0)

    h1, = ax.plot(PHI, hd, color=colour, lw=1.7, ls="--", label=r"$H_d$")
    h2, = ax.plot(PHI, hu, color=colour, lw=1.7, ls="-", label=r"$H_u$")

    su, sd = None, None
    if show_site_legend:
        su, = ax.plot(sites.phi, sites.Hu_D, ls="none", marker="o", ms=7,
                      mfc="none", mec=ps.PALETTE["teal"], mew=1.5, zorder=5)
        sd, = ax.plot(sites.phi, sites.Hd_D, ls="none", marker="s", ms=7,
                      mfc="none", mec=ps.PALETTE["teal"], mew=1.5, zorder=5)

    ax.set_xlim(24.0, 41.0)
    ax.set_ylim(0.5, 7.5)
    ax.set_xticks([25, 30, 35, 40])
    ax.set_yticks([2, 4, 6])
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"有效内摩擦角  $\varphi'$  ($^\circ$)",
        ylabel=r"归一化距离  $H/D$")

    # p′₀ 标注放右上角，不进图例
    ax.text(0.965, 0.97, rf"$p'_0 = \mathrm{{{p0:.0f}}}\ \mathrm{{kPa}}$",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10.5, color=colour)

    handles = [h1, h2,
               Patch(facecolor=ps.PALETTE["grey"], alpha=0.25)]
    labels = [r"$H_d$", r"$H_u$", "Yang (2006) 建议区间"]
    if show_site_legend:
        handles.append((su, sd))
        labels.append(r"场地实测（○ $H_u$、□ $H_d$）")
    leg = ax.legend(handles, labels, loc=legend_loc, frameon=True,
                    fontsize=8.5, handlelength=2.2, labelspacing=0.28,
                    borderpad=0.4,
                    handler_map={tuple: HandlerTuple(ndivide=2)})
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)
    ps.label_panel(ax, tag, loc="br")   # 面板标签放右下，避让左上图例


def fig_sand(sites):
    """图 3-2a：砂土窗口律，按 p′₀ 拆两联。"""
    fig, axs = ps.new_figure(10.0, 4.3, nrows=1, ncols=2)
    # 图例避让曲线：(a) H_d 顶到上边框 → 图例放右下；(b) 曲线偏下 → 图例放左上
    sand_panel(axs[0], 50.0, sites, "(a)", legend_loc="upper left")
    sand_panel(axs[1], 200.0, sites, "(b)", legend_loc="upper left")
    fig.tight_layout()
    ps.save(fig, OUT_SAND, bbox=None)
    plt.close(fig)


# --------------------------------------------------------------- 黏土单幅
def fig_clay():
    """图 3-2b：黏土窗口律（H/D 只随 μ、κ 变，与深度/应力/q_c 无关）。"""
    fig, ax = ps.new_figure(5.0, 4.1)
    for kap in KAPPA_LEVELS:
        ax.plot(MU, [clay_curve(m, kap) for m in MU],
                color=KAPPA_GREENS[kap], lw=1.8, ls="--",
                label=rf"$\kappa = \mathrm{{{kap:.2f}}}$")

    ax.set_xlim(0.15, 0.45)
    ax.set_ylim(1.0, 5.6)
    ax.set_xticks([0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
    ax.set_yticks([2, 4])
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"有效应力泊松比  $\mu$",
        ylabel=r"归一化距离  $H/D$")

    leg = ax.legend(loc="upper right", frameon=True, fontsize=9.5,
                    title=r"回弹指数 $\kappa$", title_fontsize=9.5,
                    handlelength=2.4)
    leg.get_title().set_fontname(ps.FONT_CN)
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)

    fig.tight_layout()
    ps.save(fig, OUT_CLAY, bbox=None)
    plt.close(fig)


def main():
    sites = pd.read_csv(SAND_CSV)
    # 场地实测点取基准档（g_scale = W.G_SCALE = 0.30，操作刚度口径）
    sites = sites[(np.isclose(sites.g_scale.astype(float), W.G_SCALE, atol=1e-6))
                  & sites.n.fillna(0).astype(int).gt(0)]

    fig_sand(sites)
    fig_clay()

    # ------------------------------------------------ 数值表
    rows = []
    for p0 in P0_LEVELS:
        G = g_for_p0(p0)                # 该档围压对应的 G（Rix & Stokoe）
        hu, hd, _ze, ir = sand_curves(p0, G)
        for i in range(0, len(PHI), 5):
            rows.append(dict(
                soil="sand", var="phi_deg", value=round(float(PHI[i]), 1),
                p0_kPa=p0, G_kPa=G, Ir=float(ir[i]),
                Hu_over_D=float(hu[i]), Hd_over_D=float(hd[i]),
                w_cut_up=float(_w(2.0 * hu[i])), w_cut_dn=float(_w(2.0 * hd[i])),
                mass_loss_pct=float(100.0 * (1.0 - (_m(2 * hu[i]) + _m(2 * hd[i])) / 4.0))))
    for kap in KAPPA_LEVELS:
        for m in (0.20, 0.30, 0.40):
            h = clay_curve(m, kap)
            rows.append(dict(
                soil="clay", var="mu", value=m, p0_kPa=np.nan,
                G_kPa=float(W.g0_from_casm(113.0, mu=m, v=W.V_SPEC, kappa=kap)),
                Ir=np.nan, Hu_over_D=h, Hd_over_D=h,
                w_cut_up=float(_w(2.0 * h)), w_cut_dn=float(_w(2.0 * h)),
                mass_loss_pct=float(100.0 * (1.0 - 2.0 * _m(2.0 * h) / 4.0))))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    hu50, hd50, ze50, ir50 = sand_curves(50.0, g_for_p0(50.0))
    hu200, hd200, ze200, ir200 = sand_curves(200.0, g_for_p0(200.0))
    print(f"[window] 砂（q_c=10 MPa、G 按 Rix & Stokoe）："
          f"p′₀=50 kPa → H_u={np.interp(35, PHI, hu50):.2f} D、"
          f"H_d={np.interp(35, PHI, hd50):.2f} D；"
          f"p′₀=200 kPa → {np.interp(35, PHI, hu200):.2f} / "
          f"{np.interp(35, PHI, hd200):.2f} D")
    print(f"[window] 砂土 H_d/H_u = {np.mean(hd200 / hu200):.2f}（p′₀=200 kPa 全区间）")
    print(f"[window] 黏（μ=0.30、κ=0.05、R₀={W.R0}）：H/D = {clay_curve(W.MU, W.KAPPA):.3f}"
          f"（κ=0.02 → {clay_curve(W.MU, 0.02):.2f}，κ=0.10 → "
          f"{clay_curve(W.MU, 0.10):.2f}）")
    print(f"[window] 已保存 → {OUT_SAND}")
    print(f"[window] 已保存 → {OUT_CLAY}")


def _w(xi):
    """切点权重（ξ = s/a = 2·s/D）；公式真相源在 methods.prop_kernel。"""
    return P.boussinesq_weight_xi(xi)


def _m(xi):
    """单侧核质量 ∫₀^ξ w dξ（单位 a），闭式；ξ→∞ 时为 2.0000a。"""
    u = np.asarray(xi, float) / np.sqrt(1.0 + np.asarray(xi, float) ** 2)
    r = np.sqrt(np.clip(1.0 - u ** 2, 0.0, None))
    return float(2.0 + (u - 1.0) / max(r, 1e-12) - r)


if __name__ == "__main__":
    main()
