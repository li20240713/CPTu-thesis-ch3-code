"""
1_method/prop_kernel_shape.py — 本文卷积核形状（Boussinesq 圆盘载荷轴线解）。

feat/cavity-expansion-window（2026-11-10 重建；旧 χ/η 版已随 Prandtl 体系废弃）
--------------------------------------------------------------------------
核函数（式 3-6，本分支恒定）：

    w(s) = 1 − [ s² / (s² + (D/2)²) ]^(3/2)

唯一尺度是桩端等效圆盘半径 a = D/2（载荷面积 πD²/4 的等效圆盘），
不含任何土性参数；土性只通过窗口 [−H_u, +H_d] 进入（见 prop_window_law.py）。

两联：
    (a) 物理坐标：D = 0.2 / 0.4 / 0.6 m 三条 w(s)，标注 a = D/2
        —— 核的宽度只由桩端尺寸决定，D 越大核越宽；
    (b) 归一化 + 截断：w–s/D 三条完全重合（核形自相似，式 3-6 只依赖 s/D），
        并叠砂土窗口 [−H_u, +H_d]（式 3-10、3-11）与黏土窗口 [±H]（式 3-15）
        的代表值，标出式 (3-16) 的截断权重。

产物
----
    2Output/02_本文卷积核/Fig_prop_kernel_shape.svg   （图 3-1）
    0Data/generated/method_geometry/kernel_table.csv  （核特征数值表）

运行
----
    python 1_method/prop_kernel_shape.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_kernel as P
from methods import prop_window as W

OUT = paths.output("02_本文卷积核", "Fig_prop_kernel_shape.svg")
OUT_CSV = paths.generated("method_geometry", "kernel_table.csv")

D_LIST = (0.20, 0.40, 0.60)      # 作图用桩径 (m)
Z_MAX = 1.20                     # 物理坐标横轴半幅 (m)
XI_HALF = 0.6524                 # w = 0.5 的位置（单位 D）：s/a = 1.3048，a = D/2

# 截断位置取 §4.1 / §4.2 的算例，保证图—文—公式三处数值一致
SAND_CASE = dict(phi=35.0, G=25_000.0, p0=113.0, D=0.40)    # φ′=35°、q_c=10 MPa、kG=2.5、z=10 m
CLAY_CASE = dict(mu=W.MU, v=W.V_SPEC, kappa=W.KAPPA, r0=W.R0, p0=113.0, D=0.40)


def w_of_xi(xi):
    """归一化坐标 ξ = s/a 下的权重。"""
    xi2 = np.asarray(xi, float) ** 2
    return 1.0 - (xi2 / (1.0 + xi2)) ** 1.5


def w_of_sD(x):
    """以 s/D 为自变量的权重（a = D/2 ⇒ ξ = 2·s/D）。"""
    return w_of_xi(2.0 * np.asarray(x, float))


def mass_single_side(xi):
    """单侧核质量 ∫₀^ξ w dξ（以 a 为单位）；ξ → ∞ 时解析值为 2.0000a。

    解析式（换元 u = ξ/√(1+ξ²) 后积分得）：
        I(ξ) = 2 + (u − 1)/√(1 − u²) − √(1 − u²)
    ⚠ 不要用等距网格的 trapz 做这件事：尾部 w ≈ 1.5/ξ² 衰减慢，粗网格会高估
      ~6%（曾算出 2.126a），必须用闭式或换元后积分。
    """
    xi = np.asarray(xi, float)
    u = xi / np.sqrt(1.0 + xi ** 2)
    r = np.sqrt(np.clip(1.0 - u ** 2, 0.0, None))
    return 2.0 + (u - 1.0) / np.maximum(r, 1e-12) - r


def cases():
    """两类土的截断位置（以 D 为单位），与 §4.1/§4.2 算例一致。"""
    D = SAND_CASE["D"]
    hu, hd, zeta, ir, _ = W.yang_window(SAND_CASE["phi"], SAND_CASE["G"],
                                        SAND_CASE["p0"], D)
    sand = dict(Hu=hu / D, Hd=hd / D, zeta=zeta, Ir=ir)

    G0 = W.g0_from_casm(CLAY_CASE["p0"], mu=CLAY_CASE["mu"],
                        v=CLAY_CASE["v"], kappa=CLAY_CASE["kappa"])
    hs, _hd2, ca = W.moyu_window(D, CLAY_CASE["p0"], G0, r0=CLAY_CASE["r0"])
    clay = dict(H=hs / D, c_a=ca, G0=G0)
    return sand, clay


def main():
    sand, clay = cases()
    z = np.linspace(-Z_MAX, Z_MAX, 2401)

    fig, axs = ps.new_figure(10.0, 4.6, nrows=1, ncols=2)

    # ------------------------------------------------ (a) 物理坐标
    ax = axs[0]
    for D, key in zip(D_LIST, ("navy", "teal", "amber")):
        ax.plot(z, P.weight_s(z, D), color=ps.PALETTE[key], lw=1.7,
                label=rf"$D$ = {D:.1f} m")
    D0 = 0.40                                     # a = D/2 的标注取 D = 0.4
    ax.annotate("", xy=(D0 / 2, 0.70), xytext=(0.0, 0.70),
                arrowprops=dict(arrowstyle="<->", lw=1.0,
                                color=ps.PALETTE["grey"]))
    ax.text(D0 / 4, 0.735, r"$a = D/2$", ha="center", va="bottom", fontsize=11)
    ax.set_xlim(-Z_MAX, Z_MAX)
    ax.set_ylim(0.0, 1.10)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.2, 0.5, 0.8, 1.0])
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"距桩端距离  $s$  ($\mathrm{m}$)",
        ylabel=r"权重  $w$")
    leg = ax.legend(loc="upper right", frameon=True, fontsize=10,
                    title=r"桩径 $D$", title_fontsize=10)
    leg.get_title().set_fontname(ps.FONT_CN)
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)
    ps.label_panel(ax, "(a)")

    # ------------------------------------------------ (b) 归一化 + 截断
    ax = axs[1]
    xx = np.linspace(-3.6, 5.6, 3001)
    hu, hd, hc = sand["Hu"], sand["Hd"], clay["H"]

    ax.axvspan(-hu, hd, color=ps.PALETTE["amber"], alpha=0.10, lw=0, zorder=0)
    ax.axvspan(-hc, hc, color=ps.PALETTE["teal"], alpha=0.10, lw=0, zorder=0)

    for D, key, lsty, mk, mks in zip(
            D_LIST, ("navy", "teal", "amber"),
            ("-", (0, (5, 2)), (0, (2, 2))),
            (None, "o", "^"), (0, 9, 9)):
        ax.plot(xx, w_of_sD(xx), color=ps.PALETTE[key], lw=1.7, ls=lsty,
                marker=mk, markevery=380, markersize=mks,
                markerfacecolor="none", markeredgewidth=1.1,
                label=rf"$D$ = {D:.1f} m")

    # 半宽 w = 0.5
    ax.plot([0.0, XI_HALF], [0.5, 0.5], color=ps.PALETTE["grey"], lw=0.9, ls=":")
    ax.plot([XI_HALF, XI_HALF], [0.0, 0.5], color=ps.PALETTE["grey"], lw=0.9, ls=":")
    ax.text(XI_HALF + 0.10, 0.545, r"半宽  $s = 0.652\,D$", fontsize=9.5,
            fontname=ps.FONT_CN, color=ps.PALETTE["grey"])

    # 截断线
    for xv, key, lsty in ((-hu, "amber", (0, (5, 2))), (hd, "amber", (0, (5, 2))),
                          (-hc, "teal", (0, (1, 1))), (hc, "teal", (0, (1, 1)))):
        ax.axvline(xv, color=ps.PALETTE[key], lw=1.1, ls=lsty, zorder=1)

    # 截断处的权重值（错位摆放，避免互相重叠）
    w_hu, w_hd = float(w_of_sD(hu)), float(w_of_sD(hd))
    w_hc = float(w_of_sD(hc))
    for xv, wv, key in ((-hu, w_hu, "amber"), (hd, w_hd, "amber"),
                        (-hc, w_hc, "teal"), (hc, w_hc, "teal")):
        ax.plot([xv], [wv], marker="o", ms=5, mfc="white",
                mec=ps.PALETTE[key], mew=1.2, zorder=4)
    ax.text(-hu - 0.12, w_hu + 0.115, rf"$w(-H_u)={w_hu:.3f}$", ha="right",
            fontsize=9.5, color=ps.PALETTE["amber"])
    ax.text(hd + 0.12, w_hd + 0.035, rf"$w(+H_d)={w_hd:.3f}$", fontsize=9.5,
            color=ps.PALETTE["amber"])
    ax.text(hc - 0.15, w_hc + 0.155, rf"$w(\pm H)={w_hc:.3f}$", ha="right",
            fontsize=9.5, color=ps.PALETTE["teal"])

    ax.set_xlim(-3.6, 5.6)
    ax.set_ylim(0.0, 1.10)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_yticks([0.0, 0.2, 0.5, 0.8, 1.0])
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"归一化距离  $s/D$",
        ylabel=r"权重  $w$")

    handles = [
        plt.Line2D([], [], color=ps.PALETTE["navy"], lw=1.7, label=r"$D$ = 0.2 m"),
        plt.Line2D([], [], color=ps.PALETTE["teal"], lw=1.7, ls=(0, (5, 2)),
                   marker="o", markevery=[0], markersize=9,
                   markerfacecolor="none", label=r"$D$ = 0.4 m"),
        plt.Line2D([], [], color=ps.PALETTE["amber"], lw=1.7, ls=(0, (2, 2)),
                   marker="^", markevery=[0], markersize=9,
                   markerfacecolor="none", label=r"$D$ = 0.6 m"),
        Patch(facecolor=ps.PALETTE["amber"], alpha=0.3,
              label=r"砂窗口  $[-H_u,\;+H_d]$"),
        Patch(facecolor=ps.PALETTE["teal"], alpha=0.3,
              label=r"黏窗口  $[-H,\;+H]$"),
    ]
    leg = ax.legend(handles=handles, loc="upper right", frameon=True,
                    fontsize=9.5, handlelength=2.4)
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)
    ps.label_panel(ax, "(b)")

    fig.tight_layout()
    ps.save(fig, OUT, bbox=None)
    plt.close(fig)

    # ------------------------------------------------ 数值表
    eq = mass_single_side(1e4)                    # ∫₀^∞ w dξ（单位 a）
    rows = []
    for D in D_LIST:
        a = D / 2
        rows.append(dict(
            D=D, a=a,
            half_width_over_D=XI_HALF,
            w_at_0p5D=float(P.boussinesq_weight(0.5 * D, a)),
            w_at_1D=float(P.boussinesq_weight(1.0 * D, a)),
            w_at_2D=float(P.boussinesq_weight(2.0 * D, a)),
            eq_half_width_over_D=2.0 * eq / 2.0))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    loss = 1.0 - (mass_single_side(2 * hu) + mass_single_side(2 * hd)) / 4.0
    loss_c = 1.0 - 2.0 * mass_single_side(2 * hc) / 4.0

    print(f"[kernel] a = D/2；w = 0.5 于 s = {XI_HALF:.4f} D；"
          f"w(1D) = {rows[0]['w_at_1D']:.4f}、w(2D) = {rows[0]['w_at_2D']:.4f}")
    print(f"[kernel] 单侧核质量 ∫₀^∞ w ds = {eq:.4f} a ⇒ 等效半宽 = {eq:.4f} a = {eq:.3f} D")
    print(f"[kernel] 砂窗口（φ′=35°、q_c=10 MPa、p′₀=113 kPa）："
          f"H_u = {hu:.2f} D、H_d = {hd:.2f} D、ζ = {sand['zeta']:.2f}")
    print(f"[kernel] 黏窗口（μ=0.30、v=2.0、κ=0.05、R₀=1.01）："
          f"H = {hc:.2f} D、c/a = {clay['c_a']:.2f}")
    print(f"[kernel] 截断权重：砂 {w_hu:.3f} / {w_hd:.3f}，黏 {w_hc:.3f}")
    print(f"[kernel] 截断质量损失：砂 {loss * 100:.1f}%，黏 {loss_c * 100:.1f}%")
    print(f"[kernel] 已保存 → {OUT}")


if __name__ == "__main__":
    main()
