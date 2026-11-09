"""
1_method/prop_mechanism_map.py — 力学映射示意图（3.2.1 基本假设与卷积框架）。

两个面板（纯示意图，除 w(ξ) 与几何比例外无数据）：
    (a) 物理问题：桩端贯入——桩身、桩端 z_tip、桩端破坏区（深度 d_d）、
        相邻的实测 qc 剖面（分层示意）；
    (b) 等效模型：弹性半空间表面等效圆盘载荷（半径 a_eff），沿轴线应力
        衰减 w(ξ)，ξ_max = 3.17 处截断。
两面板之间以箭头标注"力学等效"。

输出 2Output/02_本文卷积核/Fig_prop_mechanism_map.svg。
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_kernel as P
from methods import prop_prandtl as PR

OUT = paths.output("02_本文卷积核", "Fig_prop_mechanism_map.svg")
PREVIEW = os.environ.get("PREVIEW")

D = 1.0                                   # (a) 图坐标单位 = 桩径（示意）
Z_TIP = 2.0                               # 桩端深度（z/D）
D_D = PR.d_developing(30.0, D)            # 破坏区深度 d_d（χ=1，1.585D）

FCN = lambda s: FontProperties(family="SimSun", size=s,
                               math_fontfamily="stix")
NAVY = ps.PALETTE["navy"]
TEAL = ps.PALETTE["teal"]
AMBER = ps.PALETTE["amber"]
SOIL = "#F2EDE0"


def _qc_profile(n=841):
    """(a) 分层示意 qc 剖面（阶梯 + 0.12D 平滑），返回 (y, qc)。"""
    y = np.linspace(0.0, 4.3, n)
    edges = [(0.0, 1.0), (1.0, 1.8), (1.8, 2.6), (2.6, 3.4), (3.4, 4.3)]
    vals = [9.0, 16.0, 7.0, 19.0, 11.0]
    qc = np.zeros_like(y)
    for (y0, y1), v in zip(edges, vals):
        qc[(y >= y0) & (y < y1)] = v
    k = np.ones(25) / 25.0                 # ≈0.12D 平滑窗
    qc = np.convolve(qc, k, mode="same")
    qc[:12] = qc[12]
    qc[-12:] = qc[-13]
    return y, qc


def panel_a(ax):
    # ---------------- 土体 / 地表 ----------------
    ax.add_patch(Rectangle((-1.6, 0.0), 4.3, 4.3, fc=SOIL, ec="none",
                           zorder=0.5))
    ax.plot([-1.6, 2.7], [0.0, 0.0], color="black", lw=1.5, zorder=4)

    # 分层界线（淡点线）
    for yb in (1.0, 1.8, 2.6, 3.4):
        ax.plot([-1.6, 2.7], [yb, yb], color="0.72", lw=0.7,
                ls=(0, (2, 3)), zorder=1)

    # ---------------- 桩 ----------------
    ax.add_patch(Rectangle((-0.5, -0.5), 1.0, 2.5, fc="#C9C9C9",
                           ec="black", lw=1.2, zorder=3))
    ax.text(0.0, 0.95, "桩身", fontproperties=FCN(10), rotation=90,
            ha="center", va="center", zorder=4)
    ax.annotate("", xy=(0.5, -0.30), xytext=(-0.5, -0.30),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
    ax.text(0.62, -0.30, r"$D$", fontsize=10.5, ha="left", va="center")

    # ---------------- 桩端高程线与破坏区 ----------------
    ax.plot([-1.4, 2.55], [Z_TIP, Z_TIP], color=NAVY, lw=1.0, ls="--",
            zorder=2)
    ax.text(-1.35, Z_TIP - 0.16, r"桩端  $z_{tip}$", fontproperties=FCN(9.5),
            ha="left", va="top")

    # 破坏区（示意椭圆，深度精确到 d_d）
    bulb = Ellipse((0.0, Z_TIP + D_D / 2), width=1.9, height=D_D,
                   fc="#7FA8D9", ec=NAVY, lw=1.2, ls="--", alpha=0.45,
                   zorder=2)
    ax.add_patch(bulb)
    ax.text(0.0, Z_TIP + D_D / 2 - 0.02, "桩端破坏区\n" + r"深度 $d_d$",
            fontproperties=FCN(9.5), ha="center", va="center", zorder=4)

    # d_d 尺寸标注（左）
    ax.plot([-1.05, 0.6], [Z_TIP + D_D, Z_TIP + D_D], color="0.55", lw=0.8,
            ls="--", zorder=1)
    ax.annotate("", xy=(-1.05, Z_TIP), xytext=(-1.05, Z_TIP + D_D),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.1))
    ax.text(-1.17, Z_TIP + D_D / 2, r"$d_d$", fontsize=11, ha="right",
            va="center")

    # ---------------- 实测 qc 剖面 ----------------
    y, qc = _qc_profile()
    x0 = 1.35
    ax.plot([x0, x0], [0.0, 4.3], color="0.55", lw=0.8, ls=":", zorder=2)
    ax.plot(x0 + qc / 16.0, y, color="black", lw=1.6, zorder=4)
    ax.annotate(r"实测 $q_c$ 剖面", xy=(x0 + 13.5 / 16.0, 0.62),
                xytext=(0.78, 0.30), fontproperties=FCN(9.5),
                arrowprops=dict(arrowstyle="->", color="0.35", lw=0.9))

    ax.set_xlim(-1.6, 2.7)
    ax.set_ylim(-0.7, 4.3)
    ax.set_xticks([])
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False,
                        ylabel=r"深度  $z/D$")
    ax.set_title("物理问题：桩端贯入与破坏区", fontproperties=FCN(10.5),
                 pad=6)
    ps.label_panel(ax, "(a)")


def panel_b(ax):
    # ---------------- 土体 / 地表 ----------------
    ax.add_patch(Rectangle((-1.85, 0.0), 4.0, 3.6, fc=SOIL, ec="none",
                           zorder=0.5))
    ax.plot([-1.85, 2.15], [0.0, 0.0], color="black", lw=1.5, zorder=4)

    # ---------------- 等效圆盘载荷 ----------------
    ax.plot([-1.0, 1.0], [0.0, 0.0], color=NAVY, lw=4.0,
            solid_capstyle="butt", zorder=5)
    for x0 in (-0.84, -0.42, 0.0, 0.42, 0.84):
        ax.annotate("", xy=(x0, -0.07), xytext=(x0, -0.50),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.3))
    ax.text(0.0, -0.66, "桩端载荷", fontproperties=FCN(9.5), ha="center",
            va="center")

    ax.annotate("", xy=(1.0, 0.30), xytext=(-1.0, 0.30),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.1))
    ax.text(0.0, 0.52, r"等效圆盘半径 $a_{eff}$", fontproperties=FCN(9.5),
            ha="center", va="top")

    # ---------------- 轴线与应力衰减曲线 ----------------
    ax.plot([0.0, 0.0], [0.0, 3.42], color="0.55", lw=1.0, ls="--", zorder=2)
    xi = np.linspace(0.0, PR.XI_MAX, 700)
    w = P.boussinesq_weight(xi, 1.0)
    ax.fill_betweenx(xi, 0.0, w, color=TEAL, alpha=0.18, zorder=1)
    ax.plot(w, xi, color=TEAL, lw=2.2, zorder=5)
    ax.plot(1.0, 0.0, "o", ms=5.5, mfc=TEAL, mec=TEAL, zorder=6)
    ax.text(1.08, 0.42, r"桩端处 $w = 1$", fontproperties=FCN(9.5),
            ha="left", va="center")
    ax.annotate(r"轴线应力衰减 $w(\xi)$", xy=(float(w[280]), 1.38),
                xytext=(1.05, 1.90), fontproperties=FCN(9.5),
                arrowprops=dict(arrowstyle="->", color="0.35", lw=0.9))

    # ---------------- 截断位置（曲线终点即截断处） ----------------
    ax.plot([0.0, 1.32], [PR.XI_MAX, PR.XI_MAX], color=AMBER, lw=1.4,
            ls="--", zorder=3)
    ax.plot(w[-1], PR.XI_MAX, "o", ms=5.5, mfc=AMBER, mec=AMBER, zorder=6)
    ax.text(1.30, PR.XI_MAX - 0.25, r"截断处 $\xi_{max} = 3.17$",
            fontproperties=FCN(9.5), ha="right", va="center")

    ax.set_xlim(-1.85, 2.15)
    ax.set_ylim(-0.9, 3.6)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 1.0, 2.0, 3.0])
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False,
                        xlabel=r"归一化权重  $w$",
                        ylabel=r"深度  $\xi$")
    ax.text(0.04, 3.47, r"$\xi = z/a_{eff}$", fontsize=9, color="0.35",
            ha="left", va="center")
    ax.set_title("等效模型：弹性半空间圆盘载荷", fontproperties=FCN(10.5),
                 pad=6)
    ps.label_panel(ax, "(b)")


def main():
    ps.set_style()
    fig = plt.figure(figsize=(10.0, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.34,
                          left=0.075, right=0.975, top=0.88, bottom=0.13)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_a(ax_a)
    panel_b(ax_b)

    # ---------------- 面板间"力学等效"箭头 ----------------
    pa, pb = ax_a.get_position(), ax_b.get_position()
    x0, x1 = pa.x1 + 0.010, pb.x0 - 0.055     # 右端止步于 (b) y 轴标签之前
    arrow = FancyArrowPatch((x0, 0.50), (x1, 0.50),
                            transform=fig.transFigure,
                            arrowstyle="-|>", mutation_scale=22,
                            color="0.25", lw=1.6, shrinkA=0, shrinkB=0)
    fig.add_artist(arrow)
    fig.text(0.5 * (x0 + x1), 0.60, "力学等效", fontproperties=FCN(10),
             ha="center", va="bottom", color="0.25")

    ps.save(fig, OUT)
    if PREVIEW:
        prev = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), ".workbuddy", "tmp_preview",
            "Fig_prop_mechanism_map.png")
        os.makedirs(os.path.dirname(prev), exist_ok=True)
        fig.savefig(prev, dpi=110)
    plt.close(fig)
    print(f"[mechanism] d_d = {D_D:.3f} D, xi_max = {PR.XI_MAX:.4f}")
    print(f"[mechanism] 保存 → {OUT}")


if __name__ == "__main__":
    main()
