"""
1_method/prop_window_law.py — 卷积窗口随土性的变化律（砂 Yang 2006 / 黏 Mo & Yu 2017）。

feat/cavity-expansion-window（2026-11-10 新建）
----------------------------------------------
本文方法把「核」与「窗口」解耦后，土性只通过窗口进入（核见 prop_kernel_shape.py）：

    砂土（式 3-10、3-11，圆柱孔扩张，上下不对称）
        H_u = (D/2)(ζ − 1)tanφ′
        H_d = (D/2)(tanφ′ + ζ/cosφ′)
        ζ = [(I_r^1.8 + 50)/(η_f·I_r^0.8 + 50)]^(1/3)，I_r = G/(p′₀·tanφ′)

    黏土（式 3-15，球形孔扩张，对称）
        H_u = H_d = c − D/2，c = a[1 − exp(−A)]^(−1/3)
        G₀ ∝ p′₀ ⇒ A 与 p′₀ 无关 ⇒ H/D 为常数（与深度、应力、q_c 全无关）

两联：
    (a) 砂土：H_u/D、H_d/D 随 φ′（25–40°），按 p′₀ = 50 / 200 kPa 分带
        —— 上下恒不对称（H_d/H_u ≈ 2.3），φ′ 影响远小于 I_r（即 G/p′₀）；
        叠 Yang (2006) 建议区间与三个砂土场地的实际窗口（kG = 2.5）。
    (b) 黏土：H/D 随 μ（0.15–0.45），按 κ = 0.02 / 0.05 / 0.10 分族
        —— 常数倍 D 的"常数"由 CASM 弹性常数决定，标出现行取值 (μ=0.30, κ=0.05)。

产物
----
    2Output/02_本文卷积核/Fig_prop_window_law.svg     （图 3-2）
    0Data/generated/method_geometry/window_table.csv  （窗口数值表，正文 §5 用）

运行
----
    python 1_method/prop_window_law.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_window as W

OUT = paths.output("02_本文卷积核", "Fig_prop_window_law.svg")
OUT_CSV = paths.generated("method_geometry", "window_table.csv")
SAND_CSV = paths.generated("validation", "yang2006_sand_metrics.csv")

PHI = np.linspace(25.0, 40.0, 151)
P0_LEVELS = (50.0, 200.0)        # 浅 / 深桩端两档（kPa）
QC_MPA = 10.0                    # 作图统一取 q_c = 10 MPa
D_REF = 0.40                     # 作图参考桩径（H/D 与 D 无关，仅用于算例）
MU = np.linspace(0.15, 0.45, 121)
KAPPA_LEVELS = (0.02, 0.05, 0.10)

# Yang (2006) 对洁净砂的建议区间（上 1.5–2.5D、下 3.5–5.5D）
BAND_UP = (1.5, 2.5)
BAND_DN = (3.5, 5.5)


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


def main():
    G = W.KG * QC_MPA * 1000.0        # G = kG·q_c = 2.5 × 10 MPa = 25 MPa

    fig, axs = ps.new_figure(10.0, 4.8, nrows=1, ncols=2)

    # ------------------------------------------------ (a) 砂土
    ax = axs[0]
    ax.axhspan(*BAND_UP, color=ps.PALETTE["grey"], alpha=0.09, lw=0, zorder=0)
    ax.axhspan(*BAND_DN, color=ps.PALETTE["grey"], alpha=0.09, lw=0, zorder=0)

    colors = {50.0: ps.PALETTE["amber"], 200.0: ps.PALETTE["navy"]}
    curve_handles = []
    for p0 in P0_LEVELS:
        hu, hd, _ze, _ir = sand_curves(p0, G)
        h1, = ax.plot(PHI, hd, color=colors[p0], lw=1.7, ls="--",
                      label=rf"$H_d$，$p'_0$ = {p0:.0f} kPa")
        h2, = ax.plot(PHI, hu, color=colors[p0], lw=1.7, ls="-",
                      label=rf"$H_u$，$p'_0$ = {p0:.0f} kPa")
        curve_handles += [h1, h2]

    # 三个砂土场地的实际窗口（kG = 2.5）：两枚空心标记合并为一个图例项
    sites = pd.read_csv(SAND_CSV)
    sites = sites[(sites.kG == sites.kG.min()) & sites.n.fillna(0).astype(int).gt(0)]
    su, = ax.plot(sites.phi, sites.Hu_D, ls="none", marker="o", ms=7,
                  mfc="none", mec=ps.PALETTE["teal"], mew=1.5, zorder=5)
    sd, = ax.plot(sites.phi, sites.Hd_D, ls="none", marker="s", ms=7,
                  mfc="none", mec=ps.PALETTE["teal"], mew=1.5, zorder=5)

    ax.set_xlim(24.0, 41.0)
    ax.set_ylim(1.0, 8.0)
    ax.set_xticks([25, 30, 35, 40])
    ax.set_yticks([2, 4, 6, 8])
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"有效内摩擦角  $\varphi'$  ($^\circ$)",
        ylabel=r"窗口长度 / 桩径  $H/D$")
    handles = curve_handles + [
        Patch(facecolor=ps.PALETTE["grey"], alpha=0.25,
              label="Yang (2006) 建议区间"),
        (su, sd),
    ]
    labels = [h.get_label() for h in curve_handles] + [
        "Yang (2006) 建议区间", "场地实测（○ $H_u$、□ $H_d$）"]
    leg = ax.legend(handles, labels, loc="upper left", frameon=True,
                    fontsize=8.5, handlelength=2.2, labelspacing=0.28,
                    borderpad=0.4,
                    handler_map={tuple: HandlerTuple(ndivide=2)})
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)
    ps.label_panel(ax, "(a)")

    # ------------------------------------------------ (b) 黏土
    ax = axs[1]
    for kap, key, lsty in zip(KAPPA_LEVELS, ("teal", "navy", "amber"),
                              ((0, (5, 2)), "-", (0, (2, 2)))):
        ax.plot(MU, [clay_curve(m, kap) for m in MU], color=ps.PALETTE[key],
                lw=1.7, ls=lsty, label=rf"$\kappa$ = {kap:.2f}")

    h_now = clay_curve(W.MU, W.KAPPA)
    ax.plot([W.MU], [h_now], ls="none", marker="*", ms=13,
            mfc=ps.PALETTE["red"], mec=ps.PALETTE["red"], zorder=6)
    ax.annotate(r"现行取值  $H = %.2f\,D$" % h_now,
                xy=(W.MU, h_now), xytext=(W.MU + 0.018, h_now + 0.37),
                fontsize=9.5, fontname=ps.FONT_CN, color=ps.PALETTE["red"],
                arrowprops=dict(arrowstyle="-", lw=0.9,
                                color=ps.PALETTE["red"]))
    ax.text(0.115, 0.965, r"与深度、应力、$q_c$ 无关",
            transform=ax.transAxes, fontsize=9, fontname=ps.FONT_CN,
            va="top", color=ps.PALETTE["grey"])

    ax.set_xlim(0.15, 0.45)
    ax.set_ylim(1.2, 6.2)
    ax.set_xticks([0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
    ax.set_yticks([2, 4, 6])
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"有效应力泊松比  $\mu$",
        ylabel=r"窗口长度 / 桩径  $H/D$")
    leg = ax.legend(loc="upper right", frameon=True, fontsize=9.5,
                    title=r"回弹指数 $\kappa$", title_fontsize=9.5,
                    handlelength=2.4)
    leg.get_title().set_fontname(ps.FONT_CN)
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)
    ps.label_panel(ax, "(b)")

    fig.tight_layout()
    ps.save(fig, OUT, bbox=None)
    plt.close(fig)

    # ------------------------------------------------ 数值表
    rows = []
    for p0 in P0_LEVELS:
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

    hu50, hd50, ze50, ir50 = sand_curves(50.0, G)
    hu200, hd200, ze200, ir200 = sand_curves(200.0, G)
    print(f"[window] 砂（φ′=35°、q_c=10 MPa、kG=2.5）："
          f"p′₀=50 kPa → H_u={np.interp(35, PHI, hu50):.2f} D、"
          f"H_d={np.interp(35, PHI, hd50):.2f} D；"
          f"p′₀=200 kPa → {np.interp(35, PHI, hu200):.2f} / "
          f"{np.interp(35, PHI, hd200):.2f} D")
    print(f"[window] 砂土 H_d/H_u = {np.mean(hd200 / hu200):.2f}（p′₀=200 kPa 全区间）")
    print(f"[window] 黏（μ=0.30、κ=0.05、R₀={W.R0}）：H/D = {h_now:.3f}"
          f"（κ=0.02 → {clay_curve(W.MU, 0.02):.2f}，κ=0.10 → "
          f"{clay_curve(W.MU, 0.10):.2f}）")
    print(f"[window] 已保存 → {OUT}")


def _w(xi):
    """切点权重（ξ = s/a = 2·s/D）。"""
    x2 = np.asarray(xi, float) ** 2
    return 1.0 - (x2 / (1.0 + x2)) ** 1.5


def _m(xi):
    """单侧核质量 ∫₀^ξ w dξ（单位 a），闭式；ξ→∞ 时为 2.0000a。"""
    u = np.asarray(xi, float) / np.sqrt(1.0 + np.asarray(xi, float) ** 2)
    r = np.sqrt(np.clip(1.0 - u ** 2, 0.0, None))
    return float(2.0 + (u - 1.0) / max(r, 1e-12) - r)


if __name__ == "__main__":
    main()
