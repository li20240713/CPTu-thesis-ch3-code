"""
1_analysis/prop_window_param_clay.py — 黏土窗口参数响应（解析曲线）。

定位（2026-11-18 用户定）
------------------------
    黏土窗口 H/D = c − D/2 由 Mo & Yu (2017) 球形孔扩张闭式给出，参数只经

        A = (lnR₀/ln r*)^(1/n) · M(1+μ)κ / [3(1−2μ)v]

    进入（p′₀ 在 G₀ 与阻力项间约去 ⇒ 与应力 / q_c / 深度无关）。本图扫
    CASM 本构参数（κ、M）、弹性参数（μ、v）与数值正则化参数（R₀）。
    n、r* 只经正则化项 (lnR₀/ln r*)^(1/n) 进入、与 R₀ 完全共线，不单列
    （只在图注 / 正文交代）；R₀ 的 1.001–1.01 发散段不进图，同样只在
    正文交代「R₀→1⁺ 发散、名义值由正则化锚定」。

    (a) κ（0.01–0.50）与 μ（0.10–0.49）：同为 0.x 量级小参数，合并一格。
        μ→0.5（不可压缩极限）时 (1−2μ)→0、窗口塌缩，强非线性可见。
    (b) v（1.1–2.5）、M（1.0–2.4）与 R₀（1.01–2.5）：都围绕 1–2.5 量级，
        合并一格。v 缓升（G₀∝v，CASM 弹性式的模型推论）、M 缓降（临界
        状态强度越高塑性区越小）、R₀ 陡降后趋平。

    延长段超出文献典型取值域（κ 典型 0.02–0.10、μ 0.2–0.45、M 约
    1.0–1.4），用于展示趋势，图注须说明。

绘图标准（2026-11-18 用户定）
------------------------
    · 公式一律斜体（mathtext 默认，2026-11-18 用户改；单位保持正体）；
    · 每条曲线带数据点（空心方块 ms=5，markevery=30，2026-11-18 用户改）；
    · 无数字标注（2026-11-18 用户定；基准水平虚线亦已去掉，同日用户改）；
    · 无标题（无 suptitle / 面板标题），仅 (a)(b) 标号。

输出
----
    5_Output/02_proposed_kernel/Fig_prop_window_param_clay.svg（1×2，10×4.4）
    （2026-11-19 起归入 3.2 卷积方法图组，不再出现于 3.3 消融节）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import paths
from methods import plot_style as ps
from methods import prop_window as W

OUT_FIG = paths.output("02_proposed_kernel", "Fig_prop_window_param_clay.svg")

# ---- 基准参数（= methods/m02_proposed/prop_window.py 模块常数）----
P0_KPA = 100.0     # 任取（黏土窗口与 p′₀ 无关，分子分母同速约去）


def clay_hd(mu=W.MU, v=W.V_SPEC, kappa=W.KAPPA, r0=W.R0, M=W.M_CSL,
            r_star=W.R_STAR, n=W.N_CASM):
    """Mo & Yu (2017) 黏土窗口 H/D（D = 1 ⇒ 返回值即 H/D；上下对称）。"""
    G0 = W.g0_from_casm(P0_KPA, mu=mu, v=v, kappa=kappa)
    hu, _hd, _ca = W.moyu_window(1.0, P0_KPA, G0, r0=r0, M=M,
                                  r_star=r_star, n=n)
    return hu


BASE_HD = clay_hd()          # ≈ 2.68（全部参数取基准值；仅注释用，2026-11-18 虚线已去）

# ---- 图面规格 ----
C_KAPPA = "#174A7E"   # κ / v（蓝）
C_MU = "#C65B5B"      # μ / R₀（红）
C_M = "#2E8B57"       # M（绿）
LW = 1.5
# 曲线数据点形状（同图每条曲线不同；ms=5，2026-11-18 用户定）
MK = {"kappa": "s", "mu": "^", "v": "o", "M": "D", "r0": "p"}


def panel_a(ax):
    """(a) κ 与 μ 合并（x 0–0.5、刻度 0.1；y 0–5、刻度 1）。"""
    kap = np.linspace(0.01, 0.50, 400)
    mu = np.linspace(0.10, 0.49, 400)
    h_kap = np.array([clay_hd(kappa=k) for k in kap])
    h_mu = np.array([clay_hd(mu=m) for m in mu])

    ax.plot(kap, h_kap, "-", color=C_KAPPA, lw=LW, zorder=3, marker=MK["kappa"],
            mfc="none", mec=C_KAPPA, mew=0.9, ms=5, markevery=30,
            label=r"$\kappa$")
    ax.plot(mu, h_mu, "-", color=C_MU, lw=LW, zorder=3, marker=MK["mu"],
            mfc="none", mec=C_MU, mew=0.9, ms=5, markevery=30,
            label=r"$\mu$")

    ax.set_xlim(0.0, 0.5)
    ax.set_xticks(np.round(np.arange(0.0, 0.51, 0.1), 1))
    ax.set_ylim(0.0, 5.0)
    ax.set_yticks(np.arange(0.0, 5.0 + 1e-9, 1.0))
    ax.set_xlabel(r"$\kappa,\ \mu$", fontsize=12, labelpad=6)
    ax.set_ylabel(r"归一化窗口 $H/D$", fontsize=12, labelpad=8,
                  fontname=ps.FONT_CN)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)

    lg = ax.legend(loc="upper right", frameon=True, edgecolor="black",
                   facecolor="white", framealpha=1.0, handlelength=2.2,
                   borderpad=0.45, fontsize=10.5)
    lg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(a)")


def panel_b(ax):
    """(b) v、M 与 R₀ 合并（x 1–2.5、刻度 0.5；y 1.0–3.0、刻度 0.5）。"""
    vv = np.linspace(1.1, 2.5, 400)
    mm = np.linspace(1.0, 2.4, 400)
    rr = np.linspace(1.01, 2.5, 400)
    h_v = np.array([clay_hd(v=x) for x in vv])
    h_m = np.array([clay_hd(M=x) for x in mm])
    h_r = np.array([clay_hd(r0=x) for x in rr])

    ax.plot(vv, h_v, "-", color=C_KAPPA, lw=LW, zorder=3, marker=MK["v"],
            mfc="none", mec=C_KAPPA, mew=0.9, ms=5, markevery=30,
            label=r"$v$")
    ax.plot(mm, h_m, "-", color=C_M, lw=LW, zorder=3, marker=MK["M"],
            mfc="none", mec=C_M, mew=0.9, ms=5, markevery=30,
            label=r"$M$")
    ax.plot(rr, h_r, "-", color=C_MU, lw=LW, zorder=3, marker=MK["r0"],
            mfc="none", mec=C_MU, mew=0.9, ms=5, markevery=30,
            label=r"$R_0$")

    ax.set_xlim(1.0, 2.5)
    ax.set_xticks(np.arange(1.0, 2.5 + 1e-9, 0.5))
    ax.set_ylim(1.0, 3.0)
    ax.set_yticks(np.arange(1.0, 3.0 + 1e-9, 0.5))
    ax.set_xlabel(r"$v,\ M,\ R_0$", fontsize=12, labelpad=6)
    ax.set_ylabel(r"归一化窗口 $H/D$", fontsize=12, labelpad=8,
                  fontname=ps.FONT_CN)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)

    lg = ax.legend(loc="lower left", frameon=True, edgecolor="black",
                   facecolor="white", framealpha=1.0, handlelength=2.2,
                   borderpad=0.45, fontsize=10.5)
    lg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(b)")


def main():
    fig, axes = ps.new_figure(10.0, 4.4, nrows=1, ncols=2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.96, bottom=0.15,
                        wspace=0.28)
    panel_a(axes[0])
    panel_b(axes[1])
    ps.save(fig, OUT_FIG, dpi=300, bbox=None)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "prop_window_param_clay.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)


if __name__ == "__main__":
    main()
