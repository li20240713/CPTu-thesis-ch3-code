"""
1_analysis/proposed/prop_mindlin_schematic.py — Mindlin 解推导坐标系示意图。

feat/cavity-expansion-window（2026-12-11）
--------------------------------------------------------------------------
口径（用户 2026-12-11 确认）：Poulos & Davis (1974) §8.3.2 体系，与
1_analysis/proposed/prop_kernel_mindlin.py 的点力公式完全一致——

    * 坐标原点 O 取均质弹性半空间地表，r 轴水平、z 轴竖直向下为正；
    * 竖向集中力 P 作用于 (0, c)（c 为荷载深度）；
    * 观测点 M(r, z)，荷载点至 M 的距离 R₁，镜像点 (0, −c) 至 M 的距离 R₂：
          R₁ = √(r² + (z − c)²)，  R₂ = √(r² + (z + c)²)；
    * 镜像点位于地表以上对称位置，对应 R₂ 项（镜像荷载）。

图面为「标准坐标系示意」：地表 + 半空间、r–z 坐标轴、点力 P、深度 c 标注、
观测点 M 及其 r/z 投影、R₁/R₂ 距离线、镜像点、R₁/R₂ 闭式定义。

产物
----
    5_Output/02_proposed_kernel/Fig_prop_mindlin_schematic.svg（单幅示意）

运行
----
    python 1_analysis/proposed/prop_mindlin_schematic.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import paths
from methods import plot_style as ps

OUT_FIG = paths.output("02_proposed_kernel", "Fig_prop_mindlin_schematic.svg")

# ---- 几何布置（示意坐标，z 轴向下为正）----
C_LOAD = 2.0            # 荷载深度 c
M_R, M_Z = 1.8, 3.7     # 观测点 M(r, z)
C_IMAGE = -C_LOAD       # 镜像点 z 坐标（地表以上对称位置）

# ---- 视野范围（x 与 z 跨度相等，配合正方形画布保证出图正方形）----
X0, X1 = -2.90, 3.90    # r 方向范围
Z0, Z1 = -2.70, 4.10    # z 方向范围（Z0 为地表以上）

SURF_X0, SURF_X1 = -2.75, 3.75   # 地表线左右端（含阴影，向两侧延伸）
DIM_X_C = -1.20         # 深度 c 标注线所在 x
DIM_X_Z = 2.50          # 观测点深度 z 标注线所在 x
DIM_Z_R = 0.35          # 距离 r 标注线所在 z


def _arrow(ax, xy_from, xy_to, color, lw=1.4, style="-|>", ls="-", zorder=3):
    """.annotate 包装：只画箭头不出轴。"""
    ax.annotate("", xy=xy_to, xytext=xy_from,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                linestyle=ls, shrinkA=0, shrinkB=0),
                zorder=zorder)


def make_figure():
    """单幅 Mindlin 坐标系示意图（Poulos & Davis 口径，z 向下为正）。"""
    fig, ax = ps.new_figure(6.6, 6.6)    # 正方形画布
    ax.set_position([0.04, 0.04, 0.92, 0.92])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(X0, X1)
    ax.set_ylim(Z1, Z0)          # set_ylim(bottom, top)：bottom 取 Z1 实现翻转（z 向下为正）

    # ---- 半空间底色（地表以下浅灰）----
    ax.fill_between([SURF_X0, SURF_X1], 0.0, Z1 - 0.05,
                    color="#B0BEC5", alpha=0.18, zorder=0, lw=0)

    # ---- 地表线 + 上侧斜短线（土面符号）----
    ax.plot([SURF_X0, SURF_X1], [0.0, 0.0], color="black", lw=1.6, zorder=2)
    for xh in np.arange(SURF_X0 + 0.10, SURF_X1, 0.24):
        ax.plot([xh, xh - 0.18], [-0.20, 0.0], color="black", lw=0.9, zorder=2)
    ax.text(SURF_X0, -0.62, "地表", fontname=ps.FONT_CN, fontsize=12,
            ha="left", va="center")

    # ---- 半空间说明 ----
    ax.text(0.00, 3.00, "均质弹性半空间", fontname=ps.FONT_CN, fontsize=12,
            ha="center", va="center", zorder=5)

    # ---- 坐标轴：O、r（向右）、z（向下）----
    _arrow(ax, (0.0, 0.0), (1.15, 0.0), "black", lw=1.3)
    _arrow(ax, (0.0, 0.0), (0.0, 1.15), "black", lw=1.3)
    ax.text(-0.30, -0.38, "$O$", fontsize=13, ha="right", va="center")
    ax.text(1.34, -0.42, "$r$", fontsize=13, ha="left", va="center")
    ax.text(0.16, 1.20, "$z$", fontsize=13, ha="left", va="center")

    # ---- 深度 c 标注（左：地表 → 荷载点）----
    ax.plot([DIM_X_C, DIM_X_C], [0.0, C_LOAD], color=ps.PALETTE["grey"],
            lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.plot([DIM_X_C, 0.0], [C_LOAD, C_LOAD], color=ps.PALETTE["grey"],
            lw=0.8, ls=(0, (4, 3)), zorder=1)
    _arrow(ax, (DIM_X_C, 0.0), (DIM_X_C, C_LOAD), ps.PALETTE["grey"],
           lw=1.1, style="<|-|>", zorder=2)
    ax.text(DIM_X_C - 0.18, 0.5 * C_LOAD, "$c$", fontsize=13,
            ha="right", va="center")

    # ---- 竖向点力 P（厚箭头指向荷载点）----
    _arrow(ax, (0.0, 1.42), (0.0, C_LOAD - 0.10), ps.PALETTE["navy"],
           lw=2.6, zorder=4)
    ax.plot([0.0], [C_LOAD], marker="o", ms=7, mfc=ps.PALETTE["navy"],
            mec=ps.PALETTE["navy"], ls="none", zorder=5)
    ax.text(0.22, 1.62, "竖向点力", fontname=ps.FONT_CN, fontsize=12,
            ha="left", va="center")
    ax.text(0.22, 1.94, "$P$", fontsize=13, ha="left", va="center")

    # ---- 镜像点 (0, −c) ----
    ax.plot([0.0], [C_IMAGE], marker="o", ms=7, mfc="white",
            mec=ps.PALETTE["grey"], mew=1.3, ls="none", zorder=5)
    ax.text(0.22, C_IMAGE, "镜像点 $(0,\\,-c)$", fontname=ps.FONT_CN,
            fontsize=12, ha="left", va="center")

    # ---- 观测点 M 及其 r / z 投影 ----
    ax.plot([M_R, M_R], [M_Z, 0.0], color=ps.PALETTE["grey"], lw=0.8,
            ls=(0, (4, 3)), zorder=1)
    ax.plot([0.0, M_R], [M_Z, M_Z], color=ps.PALETTE["grey"], lw=0.8,
            ls=(0, (4, 3)), zorder=1)
    ax.plot([M_R], [M_Z], marker="o", ms=8, mfc="white", mec="black",
            mew=1.4, ls="none", zorder=5)
    ax.text(M_R + 0.15, M_Z + 0.20, "$M\\,(r,\\,z)$", fontsize=13,
            ha="left", va="center")

    # ---- 距离线 R₁（实线，荷载点 → M）与 R₂（虚线，镜像点 → M）----
    ax.plot([0.0, M_R], [C_LOAD, M_Z], color=ps.PALETTE["navy"], lw=1.4,
            zorder=3)
    ax.plot([0.0, M_R], [C_IMAGE, M_Z], color=ps.PALETTE["grey"], lw=1.2,
            ls=(0, (5, 3)), zorder=3)
    ax.text(1.04, 2.86, "$R_1$", fontsize=13, ha="left", va="center",
            color=ps.PALETTE["navy"])
    ax.text(1.30, 1.60, "$R_2$", fontsize=13, ha="left", va="center",
            color=ps.PALETTE["grey"])

    # ---- r 标注（地表下方）----
    _arrow(ax, (0.0, DIM_Z_R), (M_R, DIM_Z_R), ps.PALETTE["grey"],
           lw=1.1, style="<|-|>", zorder=2)
    ax.text(0.5 * M_R, DIM_Z_R + 0.22, "$r$", fontsize=13,
            ha="center", va="center")

    # ---- z 标注（右：地表 → 观测点深度）----
    ax.plot([M_R, DIM_X_Z], [M_Z, M_Z], color=ps.PALETTE["grey"], lw=0.8,
            ls=(0, (4, 3)), zorder=1)
    _arrow(ax, (DIM_X_Z, 0.0), (DIM_X_Z, M_Z), ps.PALETTE["grey"],
           lw=1.1, style="<|-|>", zorder=2)
    ax.text(DIM_X_Z + 0.18, 0.5 * M_Z, "$z$", fontsize=13,
            ha="left", va="center")

    # ---- R₁ / R₂ 闭式定义（半空间内左下空白区）----
    ax.text(X0 + 0.40, 3.30,
            "$R_1=\\sqrt{r^2+(z-c)^2}$\n$R_2=\\sqrt{r^2+(z+c)^2}$",
            fontsize=12, ha="left", va="top", linespacing=1.7)

    return fig


def main():
    fig = make_figure()
    ps.save(fig, OUT_FIG, bbox=None)   # bbox=None 保留正方形画布（tight 会按内容裁成矩形）
    plt.close(fig)
    print(f"[mindlin_schematic] 已保存 → {OUT_FIG}")


if __name__ == "__main__":
    main()
