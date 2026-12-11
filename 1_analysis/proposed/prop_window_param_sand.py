"""
1_analysis/prop_window_param_sand.py — 砂土窗口参数响应（解析曲线）。

定位（2026-11-18 用户定）
------------------------
    参数分析对象是「窗口」本身：砂土侧公式参数（φ′、G、σ′v）的所有影响都
    汇集到 H_u/D、H_d/D 两个数上，本图到此为止；「窗口 → qp」的弱响应段
    由 05 章工程应用承担，不在此图。

    (a) φ′ 25–40°（= prop_phi_cpt.PHI_CLIP 夹断区间，方法常数）：
        固定 G、p′₀（代表工况 qc = 5 MPa、σ′v = 42.5 kPa）扫 φ′。
        基准 φ′ = 38.3° 为该工况 Kulhawy–Mayne 反演值（方案 A，2026-11-18
        用户确认）——即方法在此代表工况的实际运行点，**不是方法常数**。
    (b) G/G_max 0.05–1.0：固定 φ′ = 反演基准值扫刚度折减系数；
        0.30 基准 = 方法口径常数 G_SCALE（非拟合参数）。G/G_max = 1.0 即
        不折减的 Rix & Stokoe G_max，此时 H_d 超出 Yang 建议带上限。
    (c) 深度 1–20 m（顶轴 σ′v 0–340 kPa，γ′ = 17）：完整链（φ′ 逐点反演 +
        G 随 σ′v 增长）扫深度；2.5 m 基准 = Bittar 型桩端代表深度。
        σ′v 的「G 通道部分抵消」不加第三条线、不做图内标注（2026-11-18
        用户定，讨论留正文）。

绘图标准（2026-11-18 用户定）
------------------------
    · 公式一律斜体（mathtext 默认，2026-11-18 用户改；单位保持正体）；
    · 每条曲线带数据点（空心圆 ms=5，markevery=20，2026-11-18 用户改）；
    · 无数字标注（基准点 = 空心圆 + 灰虚线，不标数值）；
    · 无标题（无 suptitle / 面板标题），仅 (a)(b)(c) 标号；
    · Yang 建议区间浅灰底带（上窗 1.5–2.5 D、下窗 3.5–5.5 D），带内文字
      标注已去掉（2026-11-18 用户改），改由图例项「推荐范围」说明；
    · 三格均有图例（H_u/D、H_d/D、推荐范围灰块），统一右上角
      （2026-11-18 用户定）。

输出
----
    5_Output/02_proposed_kernel/Fig_prop_window_param_sand.svg（1×3，13×4.6）
    （2026-11-19 起归入 3.2 卷积方法图组，不再出现于 3.3 消融节）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import paths
from methods import plot_style as ps
from methods import prop_window as W
from methods import prop_phi_cpt as PH

OUT_FIG = paths.output("02_proposed_kernel", "Fig_prop_window_param_sand.svg")

# ---- 代表工况（Bittar 型）：qc = 5 MPa、σ′v = 42.5 kPa（2.5 m、γ′ = 17）----
QC0_KPA = 5000.0
SV0_KPA = 42.5
GAMMA_EFF = 17.0
Z_BASE = 2.5                                  # Bittar 型桩端代表深度（m）
PHI_BASE = float(PH.phi_kulhawy_mayne(QC0_KPA, SV0_KPA))   # ≈ 38.3°（方案 A）
P0_BASE = (1.0 + 2.0 * W.K0) / 3.0 * SV0_KPA  # 平均有效围压（kPa）

# ---- 图面规格 ----
C_HU = "#174A7E"          # H_u/D 曲线色
C_HD = "#C65B5B"          # H_d/D 曲线色
LW = 1.5                  # 曲线线宽（用户标准）
Y_LIM = (0.0, 10.0)
Y_STEP = 2.0
BAND_UP = (1.5, 2.5)      # Yang 建议区间（上窗）
BAND_DN = (3.5, 5.5)      # Yang 建议区间（下窗）
C_BAND = "#c9c9c9"


def _yang(phi_deg, G_kpa, p0_kpa):
    """Yang (2006) 窗口，D = 1 ⇒ 返回值即 H/D。"""
    hu, hd, _z, _ir, _d = W.yang_window(phi_deg, G_kpa, p0_kpa, 1.0)
    return hu, hd


def _bands(ax):
    """Yang 建议区间浅灰底带（zorder 最低）。"""
    ax.axhspan(*BAND_UP, color=C_BAND, alpha=0.5, zorder=0)
    ax.axhspan(*BAND_DN, color=C_BAND, alpha=0.5, zorder=0)


def _style_axes(ax, xticks, xlabels=None):
    ax.set_ylim(*Y_LIM)
    ax.set_yticks(np.arange(Y_LIM[0], Y_LIM[1] + 1e-9, Y_STEP))
    ax.set_xticks(xticks)
    ax.set_ylabel(r"归一化窗口 $H/D$", fontsize=12, labelpad=8,
                  fontname=ps.FONT_CN)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)


def _legend(ax):
    """统一图例：曲线 + 「推荐范围」灰块，右上角（2026-11-18 用户定）。"""
    handles, labels = ax.get_legend_handles_labels()
    handles.append(mpatches.Patch(facecolor=C_BAND, alpha=0.5,
                                  label="推荐范围"))
    lg = ax.legend(handles=handles, loc="upper right", frameon=True,
                   edgecolor="black", facecolor="white", framealpha=1.0,
                   handlelength=2.2, borderpad=0.45, fontsize=10.5,
                   labelspacing=0.35)
    lg.get_frame().set_linewidth(1.0)
    plt.setp(lg.get_texts(), fontfamily=ps.FONT_CN)


def panel_a(ax):
    """(a) φ′ 响应：固定 G、p′₀（代表工况）扫 φ′（横轴 = 夹断区间）。"""
    G = W.g_from_cpt(QC0_KPA, SV0_KPA)
    phis = np.linspace(*PH.PHI_CLIP, 300)
    hu = np.empty_like(phis)
    hd = np.empty_like(phis)
    for i, p in enumerate(phis):
        hu[i], hd[i] = _yang(p, G, P0_BASE)

    _bands(ax)
    ax.plot(phis, hu, "-", color=C_HU, lw=LW, zorder=3, marker="o",
            mfc="none", mec=C_HU, mew=0.9, ms=5, markevery=20,
            label=r"$H_u/D$")
    ax.plot(phis, hd, "-", color=C_HD, lw=LW, zorder=3, marker="o",
            mfc="none", mec=C_HD, mew=0.9, ms=5, markevery=20,
            label=r"$H_d/D$")

    # 基准：φ′ = 代表工况反演值（方案 A）——只保留参考虚线，不标数据点
    ax.axvline(PHI_BASE, ls="--", color="0.55", lw=1.0, zorder=2)

    _style_axes(ax, [25.0, 30.0, 35.0, 40.0])
    ax.set_xlim(*PH.PHI_CLIP)
    ax.set_xlabel(r"$\varphi'$ (°)", fontsize=12, labelpad=6)

    _legend(ax)
    ps.label_panel(ax, "(a)")


def panel_b(ax):
    """(b) G/G_max 响应：固定 φ′ = 反演基准值扫刚度折减系数。"""
    gs = np.linspace(0.05, 1.0, 300)
    hu = np.empty_like(gs)
    hd = np.empty_like(gs)
    for i, g in enumerate(gs):
        G = W.g_from_cpt(QC0_KPA, SV0_KPA, scale=g)
        hu[i], hd[i] = _yang(PHI_BASE, G, P0_BASE)

    _bands(ax)
    ax.plot(gs, hu, "-", color=C_HU, lw=LW, zorder=3, marker="o",
            mfc="none", mec=C_HU, mew=0.9, ms=5, markevery=20,
            label=r"$H_u/D$")
    ax.plot(gs, hd, "-", color=C_HD, lw=LW, zorder=3, marker="o",
            mfc="none", mec=C_HD, mew=0.9, ms=5, markevery=20,
            label=r"$H_d/D$")

    # 基准：0.30（方法口径常数）——只保留参考虚线，不标数据点
    ax.axvline(W.G_SCALE, ls="--", color="0.55", lw=1.0, zorder=2)

    _style_axes(ax, np.round(np.arange(0.0, 1.01, 0.2), 1))
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel(r"$G/G_{max}$", fontsize=12, labelpad=6)
    _legend(ax)
    ps.label_panel(ax, "(b)")


def panel_c(ax):
    """(c) 深度响应：完整链（φ′ 反演 + G 随 σ′v）扫深度，顶轴 σ′v。"""
    zs = np.linspace(1.0, 20.0, 300)
    sv = GAMMA_EFF * zs
    phis = PH.phi_kulhawy_mayne(np.full_like(zs, QC0_KPA), sv)
    hu = np.empty_like(zs)
    hd = np.empty_like(zs)
    for i, (s, p) in enumerate(zip(sv, phis)):
        G = W.g_from_cpt(QC0_KPA, s)
        p0 = (1.0 + 2.0 * W.K0) / 3.0 * s
        hu[i], hd[i] = _yang(p, G, p0)

    _bands(ax)
    ax.plot(zs, hu, "-", color=C_HU, lw=LW, zorder=3, marker="o",
            mfc="none", mec=C_HU, mew=0.9, ms=5, markevery=20,
            label=r"$H_u/D$")
    ax.plot(zs, hd, "-", color=C_HD, lw=LW, zorder=3, marker="o",
            mfc="none", mec=C_HD, mew=0.9, ms=5, markevery=20,
            label=r"$H_d/D$")

    # 基准：2.5 m（Bittar 型桩端代表深度）——只保留参考虚线，不标数据点
    ax.axvline(Z_BASE, ls="--", color="0.55", lw=1.0, zorder=2)

    _style_axes(ax, [0.0, 5.0, 10.0, 15.0, 20.0])
    ax.set_xlim(0.0, 20.0)
    ax.set_xlabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=6)

    # 顶轴：σ′v（γ′ = 17，与主轴线性对应）
    ax_t = ax.twiny()
    ax_t.set_xlim(0.0, 20.0)
    sv_ticks = [0.0, 100.0, 200.0, 300.0]
    ax_t.set_xticks([s / GAMMA_EFF for s in sv_ticks])
    ax_t.set_xticklabels([f"{s:.0f}" for s in sv_ticks])
    ax_t.set_xlabel(r"$\sigma'_v$ ($\mathrm{kPa}$)", fontsize=12,
                    labelpad=6)
    ax_t.spines["top"].set_linewidth(1.5)
    ax_t.spines["bottom"].set_visible(False)
    ax_t.spines["left"].set_visible(False)
    ax_t.spines["right"].set_visible(False)
    ax_t.tick_params(axis="x", which="major", labelsize=12, pad=4,
                     direction="out", width=1.5, length=6)
    ax_t.tick_params(axis="y", left=False, labelleft=False)
    plt.setp(ax_t.get_xticklabels(), fontname=ps.FONT_EN)
    _legend(ax)
    ps.label_panel(ax, "(c)")


def main():
    fig, axes = ps.new_figure(13.0, 4.6, nrows=1, ncols=3)
    fig.subplots_adjust(left=0.062, right=0.985, top=0.86, bottom=0.155,
                        wspace=0.32)
    panel_a(axes[0])
    panel_b(axes[1])
    panel_c(axes[2])
    ps.save(fig, OUT_FIG, dpi=300, bbox=None)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "prop_window_param_sand.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)


if __name__ == "__main__":
    main()
