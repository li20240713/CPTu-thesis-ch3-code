"""
1_method/prop_window_schematic.py — 小孔扩张机构与卷积窗口的几何示意。

feat/cavity-expansion-window（2026-11-10 新建；替代已废弃的 Prandtl 机构图）
--------------------------------------------------------------------
本文的窗口长度不是凑出来的，而是小孔扩张理论给出的影响区外缘：

    砂土（式 3-7–3-11，圆柱孔扩张，排水）
        ζ = 塑性区半径 / 孔半径，I_r = G/(p′₀tanφ′)
        H_u = (D/2)(ζ − 1)tanφ′                ← 上侧只有扰动，短
        H_d = (D/2)(tanφ′ + ζ/cosφ′)           ← 下侧是承载力机构，长

    黏土（式 3-12–3-15，球形孔扩张，不排水）
        孔半径 a = D/2 从 0 扩至 a，弹塑性边界 c
        H_u = H_d = c − D/2                     ← 对称假设（上侧受桩身遮挡，偏保守）

两联（横轴以 D 为单位；纵轴为相对桩端的深度 s/D，向下为正、屏幕上向下）：
    (a) 砂土：上短下长的非对称窗口 + 塑性区轮廓 + 尺寸线 H_u、H_d；
    (b) 黏土：球形孔 a 与弹塑性边界 c 的同心几何 + H = c − a 的对称窗口。

⚠ 本图是**定性示意**：各元素的相对比例按式 3-10/3-11 与 3-14 的算例给定，
  但轮廓形状仅为示意（一维算子只用 H_u、H_d 两个数，二维形态不进入计算）。
⚠ 坐标系：数据坐标 y 向下为正（深度），Arc/Wedge 的"桩端以下"对应
  theta ∈ [0°, 180°]（sinθ > 0），不是常规的 [180°, 360°]——曾因此把黏土
  的圆弧画到桩端上方，已修正。

产物
----
    2Output/02_本文卷积核/Fig_prop_window_schematic.svg   （图 3-3）

运行
----
    python 1_method/prop_window_schematic.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Polygon, Rectangle, Wedge

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_window as W

OUT = paths.output("02_本文卷积核", "Fig_prop_window_schematic.svg")

D = 0.40                       # 算例桩径 (m)
PHI = 35.0
P0 = 113.0                     # 算例 p′₀ (kPa)
SV0 = 3.0 * P0 / (1.0 + 2.0 * W.K0)          # 对应 σ′v0 = 169.5 kPa
G = W.g_from_cpt(10.0 * 1000.0, SV0)         # Rix & Stokoe：q_c=10 MPa
MU, V, KAPPA, R0 = W.MU, W.V_SPEC, W.KAPPA, W.R0

SHAFT_TOP = -4.6               # 桩身顶端（D 单位，负=桩端以上）
FILL_PILE = "#DCDCDC"


def _dim(ax, x, y0, y1, text, color, side="left", fs=10.5):
    """竖向尺寸线（双箭头 + 文字）。数据坐标 y 向下为正。"""
    ax.annotate("", xy=(x, y0), xytext=(x, y1),
                arrowprops=dict(arrowstyle="<->", lw=1.0, color=color,
                                shrinkA=0, shrinkB=0))
    xt = x - 0.12 if side == "left" else x + 0.12
    ax.text(xt, 0.5 * (y0 + y1), text, ha="right" if side == "left" else "left",
            va="center", fontsize=fs, color=color, fontname=ps.FONT_CN)


def _pile(ax, label="桩"):
    """桩身矩形 + 桩端线 + 桩端标注。"""
    ax.add_patch(Rectangle((-0.5, SHAFT_TOP), 1.0, -SHAFT_TOP,
                           facecolor=FILL_PILE, edgecolor="black",
                           lw=1.2, zorder=4))
    ax.text(0.0, SHAFT_TOP + 0.26, label, ha="center", va="top",
            fontsize=11, fontname=ps.FONT_CN, zorder=5)
    ax.plot([-0.62, 0.62], [0, 0], color="black", lw=2.0, zorder=7)
    ax.text(0.74, 0.0, "桩端", ha="left", va="center", fontsize=10,
            fontname=ps.FONT_CN, zorder=7)


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=10.5, fontname=ps.FONT_CN, pad=8)
    ax.text(0.02, 0.02, "示意，未按统一比例", transform=ax.transAxes,
            fontsize=8.5, fontname=ps.FONT_CN, va="bottom",
            color=ps.PALETTE["grey"])


def panel_sand(ax):
    hu, hd, zeta, ir, _delta = W.yang_window(PHI, G, P0, D)
    hu, hd = hu / D, hd / D

    _pile(ax)

    # 上侧扰动区（桩身两侧条带）
    for x0 in (-1.55, 0.5):
        ax.add_patch(Rectangle((x0, -hu), 1.05, hu,
                               facecolor=ps.PALETTE["teal"], alpha=0.16,
                               edgecolor=ps.PALETTE["teal"], lw=1.0,
                               ls=(0, (4, 2)), zorder=2))

    # 下侧承载区（轮廓示意）
    pts = [(0.5, 0.0), (1.45, 0.55), (1.62, 0.42 * hd), (1.12, 0.80 * hd),
           (0.45, 0.97 * hd), (0.0, hd), (-0.45, 0.97 * hd),
           (-1.12, 0.80 * hd), (-1.62, 0.42 * hd), (-1.45, 0.55), (-0.5, 0.0)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=ps.PALETTE["amber"],
                         alpha=0.18, edgecolor=ps.PALETTE["amber"],
                         lw=1.1, ls=(0, (4, 2)), zorder=2))

    # 尺寸线（左侧）
    _dim(ax, -2.05, -hu, 0.0, r"$H_u$", ps.PALETTE["teal"])
    _dim(ax, -2.05, 0.0, hd, r"$H_d$", ps.PALETTE["amber"])
    ax.plot([-2.12, -0.5], [-hu, -hu], color=ps.PALETTE["teal"], lw=0.6,
            ls=":", zorder=1)
    ax.plot([-2.12, 0.0], [hd, hd], color=ps.PALETTE["amber"], lw=0.6,
            ls=":", zorder=1)

    # 区域标注
    ax.annotate("上侧扰动区", xy=(1.05, -0.45 * hu), xytext=(2.0, -hu - 0.65),
                fontsize=10, fontname=ps.FONT_CN, color=ps.PALETTE["teal"],
                ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.9,
                                color=ps.PALETTE["teal"]))
    ax.annotate("下侧承载机构\n（塑性区轮廓）", xy=(1.05, 0.62 * hd),
                xytext=(2.1, 0.52 * hd), fontsize=10, fontname=ps.FONT_CN,
                color=ps.PALETTE["amber"], ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.9,
                                color=ps.PALETTE["amber"]))

    # 中间量（桩身左侧空档）与公式（底部居中）
    ax.text(-2.55, -3.1, r"$\zeta = %.2f$" % zeta + "\n" + r"$I_r = %.0f$" % ir,
            fontsize=9.5, ha="left", va="top", color=ps.PALETTE["grey"])
    ax.text(0.0, hd + 0.42,
            r"$H_u = \dfrac{D}{2}(\zeta-1)\tan\varphi'$" + "\n" +
            r"$H_d = \dfrac{D}{2}\left(\tan\varphi' + "
            r"\dfrac{\zeta}{\cos\varphi'}\right)$",
            ha="center", va="top", fontsize=10.5)

    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(hd + 1.45, SHAFT_TOP - 0.35)
    _title(ax, "砂土 — 圆柱孔扩张（Yang, 2006）")


def panel_clay(ax):
    G0 = W.g0_from_casm(P0, mu=MU, v=V, kappa=KAPPA)
    h, _h2, ca = W.moyu_window(D, P0, G0, r0=R0)
    h = h / D
    a_D, c_D = 0.5, 0.5 * ca            # 以 D 为单位

    _pile(ax)

    # 弹塑性边界 c 与等效球形孔 a（均画桩端以下半边；y 向下为正 ⇒ theta 0–180）
    ax.add_patch(Wedge((0.0, 0.0), c_D, 0, 180,
                       facecolor=ps.PALETTE["teal"], alpha=0.10,
                       edgecolor="none", zorder=2))
    ax.add_patch(Arc((0.0, 0.0), 2 * c_D, 2 * c_D, theta1=0, theta2=180,
                     color=ps.PALETTE["teal"], lw=1.4, ls=(0, (4, 2)),
                     zorder=3))
    ax.add_patch(Wedge((0.0, 0.0), a_D, 0, 180,
                       facecolor=ps.PALETTE["amber"], alpha=0.35,
                       edgecolor="none", zorder=5))
    ax.add_patch(Arc((0.0, 0.0), 2 * a_D, 2 * a_D, theta1=0, theta2=180,
                     color=ps.PALETTE["amber"], lw=1.4, zorder=6))

    # 半径尺寸线（45° 方向）
    ax.annotate("", xy=(a_D * 0.707, a_D * 0.707), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", lw=1.0,
                                color=ps.PALETTE["amber"]))
    ax.text(0.62, 0.30, r"$a = D/2$", fontsize=9.5,
            color=ps.PALETTE["amber"], ha="left", va="center")
    ax.annotate("", xy=(c_D * 0.707, c_D * 0.707), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", lw=1.0,
                                color=ps.PALETTE["teal"]))
    ax.text(c_D * 0.74, c_D * 0.70, r"$c$", fontsize=11,
            color=ps.PALETTE["teal"], ha="left", va="center")

    # 竖向 H（左）
    _dim(ax, -2.75, 0.0, h, r"$H$", ps.PALETTE["grey"])
    ax.plot([-2.82, 0.0], [h, h], color=ps.PALETTE["grey"], lw=0.6, ls=":",
            zorder=1)
    ax.text(-2.75, h + 0.30, r"$H_u = H_d$", fontsize=9.5,
            color=ps.PALETTE["grey"], ha="left", va="top")
    ax.annotate(r"$H = c - D/2$", xy=(0.0, h), xytext=(0.85, h + 0.28),
                fontsize=10, ha="left", va="top",
                arrowprops=dict(arrowstyle="-", lw=0.8,
                                color=ps.PALETTE["grey"]))

    # 公式（底部居中）
    ax.text(0.0, h + 1.0,
            r"$c = a\left[1-\exp(-A)\right]^{-1/3}$" + "\n" +
            r"$A = (\ln R_0/\ln r^*)^{1/n}\,M p'_0/(2G_0)$",
            ha="center", va="top", fontsize=10.5)

    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(h + 1.75, SHAFT_TOP - 0.35)
    _title(ax, "黏土 — 球形孔扩张（Mo & Yu, 2017）")


def main():
    fig, axs = ps.new_figure(10.0, 5.8, nrows=1, ncols=2)

    for ax in axs:
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")

    panel_sand(axs[0])
    panel_clay(axs[1])

    ps.label_panel(axs[0], "(a)")
    ps.label_panel(axs[1], "(b)")

    fig.tight_layout()
    ps.save(fig, OUT, bbox=None)
    plt.close(fig)

    hu, hd, zeta, ir, _ = W.yang_window(PHI, G, P0, D)
    G0 = W.g0_from_casm(P0, mu=MU, v=V, kappa=KAPPA)
    h, _h2, ca = W.moyu_window(D, P0, G0, r0=R0)
    print(f"[schematic] 砂（φ′={PHI:.0f}°、q_c=10 MPa、p′₀={P0:.0f} kPa）："
          f"ζ={zeta:.2f}、I_r={ir:.0f} → H_u={hu / D:.2f} D、H_d={hd / D:.2f} D")
    print(f"[schematic] 黏（μ={MU:.2f}、v={V:.1f}、κ={KAPPA:.2f}、R₀={R0}）："
          f"G₀={G0:.0f} kPa、c/a={ca:.2f} → H={h / D:.2f} D")
    print(f"[schematic] 已保存 → {OUT}")


if __name__ == "__main__":
    main()
