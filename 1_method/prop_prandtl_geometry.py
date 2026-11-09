"""
1_method/prop_prandtl_geometry.py — Prandtl 破坏机构几何示意图（3.2.2 尺度锚定）。

两个面板（全部按 methods/prop_prandtl.spiral_geometry 真实几何绘制，φ = 30°，B = 1）：
    (a) 机构全貌：桩端（基础底面）→ Ⅰ 楔形区 → Ⅱ 径向剪切区（对数螺旋）→
        Ⅲ 被动区；标注 h（楔形深）、d_d^P = 1.585B（滑裂面最大深度）、
        基础边缘处的破坏面角 45°+φ/2。机构关于桩轴对称，图中示出右半。
    (b) 破坏深度取法对比：正确 d_d^P（螺旋最大深度，1.585B）vs 错误
        h + 末端深度（2.104B，楔形深 h 重复计入，偏大 33%）。

输出 2Output/02_本文卷积核/Fig_prop_prandtl_geometry.svg。
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_prandtl as PR

OUT = paths.output("02_本文卷积核", "Fig_prop_prandtl_geometry.svg")
PREVIEW = os.environ.get("PREVIEW")

PHI = 30.0
G = PR.spiral_geometry(PHI, B=1.0)
H, R0, R1 = G["h"], G["r0"], G["r1"]
XS, YS = G["x"], G["y"]                      # 螺旋（C → 末端）
D_MAX = G["d_max"]                           # 1.5853（滑裂面最大深度）
X_END, Y_END = float(XS[-1]), float(YS[-1])  # 螺旋末端
I_MAX = int(np.argmax(YS))
X_M, Y_M = float(XS[I_MAX]), float(YS[I_MAX])          # 最大深度点 M
# 末端沿 45°−φ/2 仰角直上基础底面
_RISE = np.deg2rad(45.0 - PHI / 2.0)
X_SURF = X_END + Y_END / np.tan(_RISE)
D_WRONG = H + R1 * np.sin(_RISE)             # h + 末端深度（错误口径）

FCN = lambda s: FontProperties(family="SimSun", size=s,
                               math_fontfamily="stix")
NAVY = ps.PALETTE["navy"]
RED = ps.PALETTE["red"]
GREY = "0.45"


def panel_a(ax):
    # ---------------- 地表与桩 ----------------
    ax.plot([-1.3, 5.3], [0.0, 0.0], color="black", lw=1.5, zorder=4)
    ax.add_patch(Rectangle((-0.5, -1.7), 1.0, 1.7, fc="#C9C9C9",
                           ec="black", lw=1.2, zorder=3))
    ax.text(0.0, -0.85, "桩身", fontproperties=FCN(10), ha="center",
            va="center", zorder=4)
    for x0 in (-0.28, 0.0, 0.28):
        ax.annotate("", xy=(x0, -1.78), xytext=(x0, -2.10),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.3))

    # ---------------- 三个区 ----------------
    # Ⅰ 楔形区（弹性核）：(-B/2,0) → C(0,h) → (B/2,0)
    ax.add_patch(Polygon([(-0.5, 0.0), (0.0, H), (0.5, 0.0)], closed=True,
                         fc="#DCE8F4", ec="none", zorder=1.5))
    # Ⅱ 径向剪切区：B(B/2,0) → C → 螺旋 → 末端 → 回 B（沿 r1）
    poly_ii = [(0.5, 0.0), (0.0, H)] + list(zip(XS, YS))
    ax.add_patch(Polygon(poly_ii, closed=True, fc="#F6EDD9", ec="none",
                         zorder=1.2))
    # Ⅲ 被动区：B → 末端 → 被动面出露点 → 沿地表回 B
    ax.add_patch(Polygon([(0.5, 0.0), (X_END, Y_END), (X_SURF, 0.0)],
                         closed=True, fc="#DFF0E2", ec="none", zorder=1.2))
    # 滑裂面边界线
    ax.plot([-0.5, 0.0, 0.5], [0.0, H, 0.0], color=NAVY, lw=1.2, zorder=3)
    ax.plot(XS, YS, color=NAVY, lw=1.8, zorder=3)
    ax.plot([0.5, X_END], [0.0, Y_END], color=NAVY, lw=1.2, zorder=3)
    ax.plot([X_END, X_SURF], [Y_END, 0.0], color=NAVY, lw=1.2, zorder=3)

    # 区名（Ⅰ 区窄小，只标序号）
    ax.text(0.0, 0.30, "Ⅰ", fontsize=11, ha="center", va="center",
            zorder=4)
    ax.text(1.15, 0.62, "Ⅱ 径向剪切区\n（对数螺旋）", fontproperties=FCN(9),
            ha="center", va="center", zorder=4)
    ax.text(2.75, 0.52, "Ⅲ 被动区", fontproperties=FCN(9), ha="center",
            va="center", zorder=4)

    # ---------------- 关键点 ----------------
    for (px, py), lab, (tx, ty), ha in (
            ((0.0, H), "$C$", (-0.14, H + 0.12), "right"),
            ((0.5, 0.0), "$B$", (0.5, -0.20), "center"),
            ((X_M, Y_M), "$M$", (X_M + 0.14, Y_M + 0.13), "left"),
            ((X_END, Y_END), "$E$", (X_END + 0.16, Y_END + 0.08), "left")):
        ax.plot(px, py, "o", ms=4.5, mfc="white", mec=NAVY, mew=1.2,
                zorder=5)
        ax.text(tx, ty, lab, fontsize=10.5, ha=ha, va="center", zorder=5)

    # ---------------- 尺寸标注 ----------------
    # h（左，紧贴桩轴）
    ax.annotate("", xy=(-0.16, 0.0), xytext=(-0.16, H),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.0))
    ax.text(-0.30, H / 2, r"$h$", fontsize=11, ha="right", va="center")

    # d_d^P（左，0 → 最大深度）
    ax.plot([-1.0, X_M], [D_MAX, D_MAX], color=GREY, lw=0.8, ls="--",
            zorder=2)
    ax.annotate("", xy=(-1.0, 0.0), xytext=(-1.0, D_MAX),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
    ax.text(-1.12, D_MAX / 2, r"$d_d^{P} = 1.585\,B$", fontsize=10.5,
            ha="right", va="center")

    # 基础边缘处破坏面角（弧 + 引出标注）
    th = np.deg2rad(np.linspace(120.0, 180.0, 40))
    ax.plot(0.5 + 0.62 * np.cos(th), 0.62 * np.sin(th), color=NAVY, lw=1.0,
            zorder=3)
    ax.annotate(r"$45^{\circ}+\phi/2$",
                xy=(0.5 + 0.62 * np.cos(np.deg2rad(150.0)),
                    0.62 * np.sin(np.deg2rad(150.0))),
                xytext=(1.75, -0.52), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="0.35", lw=0.9))

    ax.text(2.3, 2.05, "机构关于桩轴对称，图中示出右半", color=GREY,
            fontproperties=FCN(8.5), ha="center", va="center")

    ax.set_xlim(-1.3, 5.3)
    ax.set_ylim(-2.3, 2.3)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_aspect("equal", adjustable="box")
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False,
                        xlabel=r"水平距离  $x/B$", ylabel=r"深度  $y/B$")
    ax.set_title(r"Prandtl 破坏机构  $\phi = 30^{\circ}$",
                 fontproperties=FCN(10.5), pad=6)
    ps.label_panel(ax, "(a)")


def panel_b(ax):
    # ---------------- 参考系：基础底面 + 竖轴 ----------------
    ax.plot([-0.35, 0.5], [0.0, 0.0], color=NAVY, lw=2.5,
            solid_capstyle="butt", zorder=5)
    ax.text(0.62, -0.22, "基础底面（桩端）", fontproperties=FCN(9),
            ha="left", va="center")
    ax.plot([0.0, 0.0], [0.0, 2.35], color=GREY, lw=0.9, ls="--", zorder=1)

    # 螺旋与楔形边（淡）
    ax.plot(XS, YS, color=NAVY, lw=1.2, alpha=0.45, zorder=2)
    ax.plot([0.5, 0.0], [0.0, H], color=NAVY, lw=1.0, alpha=0.30, zorder=2)

    # 关键点与参考线
    ax.plot(0.0, H, "o", ms=4.5, mfc="white", mec=NAVY, mew=1.2, zorder=5)
    ax.text(-0.16, H + 0.10, "$C$", fontsize=10.5, ha="right", va="center")
    ax.plot([0.0, X_END], [Y_END, Y_END], color=GREY, lw=0.8, ls="--",
            zorder=1)
    ax.plot(X_END, Y_END, "o", ms=4.5, mfc="white", mec=NAVY, mew=1.2,
            zorder=5)
    ax.text(X_END + 0.16, Y_END + 0.10, "末端 $E$", fontproperties=FCN(9.5),
            ha="left", va="center")
    ax.plot(X_M, Y_M, "o", ms=4.5, mfc=NAVY, mec=NAVY, zorder=5)

    # h 尺寸
    ax.annotate("", xy=(-0.26, 0.0), xytext=(-0.26, H),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.0))
    ax.text(-0.40, H / 2, r"$h$", fontsize=11, ha="right", va="center")

    # ---------------- 正确 / 错误两条深度线 ----------------
    ax.plot([0.0, 3.0], [D_MAX, D_MAX], color=NAVY, lw=1.4, ls="--",
            zorder=3)
    ax.text(0.12, D_MAX - 0.20, r"正确  $d_d^{P} = 1.585\,B$",
            fontproperties=FCN(9.5), ha="left", va="center", color=NAVY)
    ax.plot([0.0, 3.0], [D_WRONG, D_WRONG], color=RED, lw=1.4, ls="--",
            zorder=3)
    ax.text(0.12, D_WRONG + 0.10, r"错误  $2.104\,B$，h 重复计入",
            fontproperties=FCN(9.5), ha="left", va="top", color=RED)

    # 重复计入区（阴影带）
    ax.fill_between([0.0, 3.0], D_MAX, D_WRONG, color=RED, alpha=0.10,
                    zorder=1)
    ax.text(1.75, (D_MAX + D_WRONG) / 2, "偏大 33%", fontproperties=FCN(9),
            ha="center", va="center", color=RED)

    ax.set_xlim(-0.5, 3.35)
    ax.set_ylim(-0.45, 2.45)
    ax.set_xticks([])
    ax.set_yticks([0, 1, 2])
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False,
                        ylabel=r"深度  $y/B$")
    ax.set_title(r"破坏深度 $d_d$ 的取法对比", fontproperties=FCN(10.5),
                 pad=6)
    ps.label_panel(ax, "(b)")


def main():
    ps.set_style()
    fig = plt.figure(figsize=(10.0, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.22,
                          left=0.075, right=0.975, top=0.88, bottom=0.16)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_a(ax_a)
    panel_b(ax_b)

    ps.save(fig, OUT)
    if PREVIEW:
        prev = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), ".workbuddy", "tmp_preview",
            "Fig_prop_prandtl_geometry.png")
        os.makedirs(os.path.dirname(prev), exist_ok=True)
        fig.savefig(prev, dpi=110)
    plt.close(fig)
    print(f"[prandtl] h={H:.4f}B  r0={R0:.4f}B  r1={R1:.4f}B  "
          f"M=({X_M:.3f}, {Y_M:.3f})B  E=({X_END:.3f}, {Y_END:.3f})B  "
          f"被动面出露 x={X_SURF:.3f}B")
    print(f"[prandtl] d_max={D_MAX:.4f}B（正确）  h+末端深度="
          f"{D_WRONG:.4f}B（错误）")
    print(f"[prandtl] 保存 → {OUT}")


if __name__ == "__main__":
    main()
