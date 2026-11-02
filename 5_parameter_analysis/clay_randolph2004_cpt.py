"""
5_parameter_analysis/clay_randolph2004_cpt.py — 正常固结高岭土离心机 CPTu 实测剖面
（Randolph & Hope, 2004；材料与尺寸口径 2026-10-26 按原文核正）。

数据
----
    0Data/Randolph2004/（自 0Data/otherdata/ 数字化导出，见其 README）：
        randolph2004_qnet.csv      q_net 剖面（kPa，原型深度 m，0–16）
        randolph2004_delta_u.csv   锥肩孔压 Δu 剖面（kPa）

口径与定位
----------
    * 材料是**均匀正常固结高岭土**（原文稳态梯度 16.7 kPa/m），**无桩端阻力**，
      不构成 qp 预测验证。
    * 虚线是把本文 Boussinesq 核以**锥尺度**施加于实测剖面的加权平均结果
      （χ = η = 1 中性核，alpha = 1）。锥原型直径 **D = 1.0 m**
      （10 mm 模型锥 × 100 g，原文与 CEM-CPT-Pile 配套 .m 一致）。
    * ⚠ 方法论声明：正确的链条是「特征剖面 --锥尺度核--> 探头读数」；本图把核
      加在**已被锥平滑过的实测剖面**上，属双重平滑，只用于演示"均匀近线性剖面
      上核≈恒等"（q_net 实测与卷积结果偏差 RMSE 1.35 kPa，占均值 1%）——即核的
      形状与尺度在该数据上**不可辨识**。因此本数据集不承担核的标定。

输出
----
    图 2Output/04_标定与验证/Fig_clay_randolph2004_cpt.svg（1×1，8×8，双 x 轴）
        下轴 q_net（蓝）、上轴 Δu（红），共用深度轴；两个量各配一条同色虚线
        （卷积结果），图例末两项，上轴标签与刻度为黑色。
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
from methods import prop_kernel as P

BASE = paths.data("Randolph2004")
OUT_FIG = paths.output("04_标定与验证", "Fig_clay_randolph2004_cpt.svg")

D_CONE = 1.0           # 锥原型直径（m）= 10 mm 模型锥 × 100 g（原文核正）
STEP = 0.05

LEGEND_CN = FontProperties(family="SimSun", size=9, math_fontfamily="stix")
FONT_LBL = FontProperties(family="SimSun", size=12, math_fontfamily="stix")

CONV_LBL_Q = r"$q_{net}$卷积结果"
CONV_LBL_DU = r"$\Delta u$卷积结果"
DU_COLOR = "C3"


def load_csv(fname):
    df = pd.read_csv(os.path.join(BASE, fname))
    z = df.iloc[:, 0].to_numpy(float)
    q = df.iloc[:, 1].to_numpy(float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    order = np.argsort(z)
    return z[order], q[order]


def draw_series(ax, z, q, color, label=None, conv_label=None):
    """画实测散点线；给 conv_label 时再画一条卷积结果虚线。

    返回 (实测 handle, 卷积 handle)；卷积 handle 在 scan_qp 无有效输出时为 None。
    """
    h, = ax.plot(q, z, color=color, lw=1.2, marker="o", ms=3.5, mfc="none",
                 markeredgecolor=color, markevery=2, label=label)
    if conv_label is None:
        return h, None
    zs, qs = P.scan_qp(z, q, D=D_CONE, alpha=1.0, chi=1.0, eta=1.0, step=STEP)
    if not zs.size:
        return h, None
    hs, = ax.plot(qs, zs, color=color, lw=1.1, ls="--", label=conv_label)
    return h, hs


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
    # 单幅图：共用深度轴，下轴读 q_net、上轴读 Δu（量程各自独立）
    fig, ax = ps.new_figure(8, 8, nrows=1, ncols=1)

    z1, q1 = load_csv("randolph2004_qnet.csv")
    h_q, h_conv_q = draw_series(ax, z1, q1, "C0",
                                label=r"$q_{\mathrm{net}}$（实测）",
                                conv_label=CONV_LBL_Q)
    style_depth(ax, r"$q_{\mathrm{net}}$ ($\mathrm{kPa}$)",
                (0, 350), np.arange(0, 351, 50))

    z2, q2 = load_csv("randolph2004_delta_u.csv")
    ax2 = ax.twiny()
    h_du, h_conv_du = draw_series(ax2, z2, q2, DU_COLOR,
                                  label=r"$\Delta u$（实测）",
                                  conv_label=CONV_LBL_DU)
    ax2.set_xlim(0, 200)
    ax2.set_xticks(np.arange(0, 201, 50))
    # 上轴标签与刻度统一黑色（只有曲线用 DU_COLOR 区分）
    ax2.set_xlabel(r"$\Delta u$ ($\mathrm{kPa}$)", fontproperties=FONT_LBL,
                   color="black")
    ax2.tick_params(axis="x", labelsize=12, colors="black")
    for s in ax2.spines.values():
        s.set_linewidth(1.5)
    ax2.spines["top"].set_color("black")
    ax2.set_zorder(0.5)

    # 图例顺序：两条实测在前，两条卷积结果压在最下面
    handles = [h for h in (h_q, h_du, h_conv_q, h_conv_du) if h is not None]
    ax.legend(handles, [h.get_label() for h in handles], prop=LEGEND_CN,
              loc="upper right", frameon=True)

    fig.tight_layout()
    ps.save(fig, OUT_FIG)
    print(f"已保存 {OUT_FIG}")


if __name__ == "__main__":
    main()
