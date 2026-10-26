"""
3_apply/Randolph2004_validation.py — Burswood 黏土离心机 CPTu 实测剖面（Randolph & Hope, 2004）。

数据
----
    0Data/Randolph2004/（自 0Data/otherdata/ 数字化导出，见其 README）：
        randolph2004_qnet.csv      q_net 剖面（kPa，原型深度 m，0–16）
        randolph2004_delta_u.csv   锥肩孔压 Δu 剖面（kPa）

口径
----
    本组数据**无桩端阻力**，不构成 qp 预测验证；虚线是把本文 Boussinesq 核以
    **锥尺度**施加于实测剖面的加权平均结果（χ = η = 1 中性核，alpha = 1）。
    锥原型直径按 1.12 m 取（与 Chung 2006 同一设备体系假定：100g、模型 11.2 mm），
    **待核原文**；若直径不同，只需改 D 竖线一处。

输出
----
    图 2Output/04_标定与验证/Fig_Randolph2004_profile.svg（1×2，10×4.5）
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import proposed as P

BASE = paths.data("Randolph2004")
OUT_FIG = paths.output("04_标定与验证", "Fig_Randolph2004_profile.svg")

D_CONE = 1.12          # 锥原型直径假定（m），待核原文
STEP = 0.05

LEGEND_CN = FontProperties(family="SimSun", size=9, math_fontfamily="stix")
FONT_LBL = FontProperties(family="SimSun", size=12, math_fontfamily="stix")

SMOOTH_LBL = rf"核平均（$\chi=1$，$D={D_CONE:.2f}\ \mathrm{{m}}$，假定）"


def load_csv(fname):
    df = pd.read_csv(os.path.join(BASE, fname))
    z = df.iloc[:, 0].to_numpy(float)
    q = df.iloc[:, 1].to_numpy(float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    order = np.argsort(z)
    return z[order], q[order]


def draw_series(ax, z, q, color, label=None, smooth_label=False):
    order_ok = np.all(np.diff(z) > 0)
    ax.plot(q, z, color=color, lw=1.2, marker="o", ms=3.5, mfc="none",
            markeredgecolor=color, markevery=2, label=label)
    zs, qs = P.scan_qp(z, q, D=D_CONE, alpha=1.0, chi=1.0, eta=1.0, step=STEP)
    if zs.size:
        ax.plot(qs, zs, color=color, lw=1.1, ls="--",
                label=SMOOTH_LBL if smooth_label else None)


def style_depth(ax, xlabel, xlim, xticks, ylim=(0, 16), yticks=None):
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(ylim[1], ylim[0])
    ax.set_xticks(xticks)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_xlabel(xlabel, fontproperties=FONT_LBL)
    ax.set_ylabel(r"深度 ($\mathrm{m}$)", fontproperties=FONT_LBL)


def main():
    fig, axs = ps.new_figure(10, 4.5, nrows=1, ncols=2)

    z1, q1 = load_csv("randolph2004_qnet.csv")
    ax = axs[0]
    draw_series(ax, z1, q1, "C0", label=r"$q_{\mathrm{net}}$（实测）",
                smooth_label=True)
    style_depth(ax, r"$q_{\mathrm{net}}$ ($\mathrm{kPa}$)",
                (0, 350), np.arange(0, 351, 50))
    ax.legend(prop=LEGEND_CN, loc="upper right", frameon=True)
    ps.label_panel(ax, "(a)", loc="tl")

    z2, q2 = load_csv("randolph2004_delta_u.csv")
    ax = axs[1]
    draw_series(ax, z2, q2, "C1", label=r"$\Delta u$（实测）",
                smooth_label=True)
    style_depth(ax, r"$\Delta u$ ($\mathrm{kPa}$)",
                (0, 200), np.arange(0, 201, 50))
    ax.legend(prop=LEGEND_CN, loc="upper right", frameon=True)
    ps.label_panel(ax, "(b)", loc="tl")

    fig.tight_layout()
    ps.save(fig, OUT_FIG)
    print(f"已保存 {OUT_FIG}")


if __name__ == "__main__":
    main()
