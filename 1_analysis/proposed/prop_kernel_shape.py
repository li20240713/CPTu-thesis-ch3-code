"""
1_analysis/prop_kernel_shape.py — 本文卷积核形状（Boussinesq 圆盘载荷轴线解）。

feat/cavity-expansion-window（2026-11-10 重建；2026-11-11 拆图）
--------------------------------------------------------------------------
核函数（式 3-6，本分支恒定）：

    w(s) = 1 − [ s² / (s² + (D/2)²) ]^(3/2)

唯一尺度是桩端等效圆盘半径 a = D/2（载荷面积 πD²/4 的等效圆盘），
不含任何土性参数；土性只通过窗口 [−H_u, +H_d] 进入（见 prop_window_law.py）。

三张独立图（不再用 (a)(b) 子图标注）
------------------------------------
    图 3-1  Fig_prop_kernel_shape        物理坐标：D = 0.2/0.4/0.6 m 三条 w(s)，
                                         横轴 ±1 m 贴边、纵轴 0–1.1（刻度至 1.0）；
                                         核宽只由桩端尺寸决定，D 越大核越宽。
    图 3-2  Fig_prop_kernel_window       归一化 w–s/D 的两联：
                                         (a) 砂土窗口 [−H_u, +H_d]（不对称）
                                         (b) 黏土窗口 [±H]（对称）
                                         截断点 ○ = 上界、△ = 下界，s/D = 0 处加竖虚线。

产物
----
    5_Output/02_proposed_kernel/Fig_prop_kernel_shape.svg        （图 3-1）
    5_Output/02_proposed_kernel/Fig_prop_kernel_window.svg       （图 3-2，两联）
    0_Data/generated/method_geometry/kernel_table.csv       （核特征数值表）

运行
----
    python 1_analysis/prop_kernel_shape.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import paths
from methods import plot_style as ps
from methods import prop_kernel as P
from methods import prop_window as W

OUT = paths.output("02_proposed_kernel", "Fig_prop_kernel_shape.svg")
OUT_WIN = paths.output("02_proposed_kernel", "Fig_prop_kernel_window.svg")
OUT_CSV = paths.generated("method_geometry", "kernel_table.csv")

D_LIST = (0.20, 0.40, 0.60)      # 作图用桩径 (m)
Z_MAX = 1.00                     # 物理坐标横轴半幅 (m)，刻度与边框同止于 ±1

# 截断位置取 §4.1 / §4.2 的算例，保证图—文—公式三处数值一致
SAND_CASE = dict(phi=35.0, G=W.g_from_cpt(10_000.0, 169.5), p0=113.0, D=0.40)
# φ′=35°、q_c=10 MPa、σ′v0=169.5 kPa（z≈10 m）→ G 按 Rix & Stokoe ≈112 MPa
CLAY_CASE = dict(mu=W.MU, v=W.V_SPEC, kappa=W.KAPPA, r0=W.R0, p0=113.0, D=0.40)


def w_of_xi(xi):
    """归一化坐标 ξ = s/a 下的权重（公式真相源在 methods.prop_kernel）。"""
    return P.boussinesq_weight_xi(xi)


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


# ---------------------------------------------------------------- 图 3-1 核形
def fig_kernel():
    """物理坐标下的核形：三条 w(s)，尺度只随 D 变，与土性无关。"""
    z = np.linspace(-Z_MAX, Z_MAX, 2401)
    fig, ax = ps.new_figure(5.0, 4.1)

    for D, key in zip(D_LIST, ("navy", "teal", "amber")):
        ax.plot(z, P.weight_s(z, D), color=ps.PALETTE[key], lw=1.8,
                label=rf"$D = {D:.1f}\ \mathrm{{m}}$")

    # 等效圆盘半径 a = D/2 标在 D = 0.4 曲线上
    D0 = 0.40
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

    fig.tight_layout()
    ps.save(fig, OUT, bbox=None)
    plt.close(fig)


# ------------------------------------------------ 图 3-2 窗口截断（两联）
C_SAND = "#E64A19"      # 图 (a) 曲线与窗口带（用户指定色）


def _window_panel(ax, h_lo, h_hi, colour, curve_colour, marker, win_label,
                  tag, xlim, xticks, marker_step=1.0):
    """单个土性的归一化核形 + 截断窗口。

    曲线上按 s/D 等间隔取数据点，用空心标记（(a) ○ / (b) △）；s/D = 0 处加竖虚线。
    """
    xx = np.linspace(xlim[0], xlim[1], 3001)

    ax.axvspan(h_lo, h_hi, color=colour, alpha=0.10, lw=0, zorder=0)
    # 桩端位置：s/D = 0
    ax.axvline(0.0, color=ps.PALETTE["grey"], lw=1.0, ls=(0, (4, 3)), zorder=1)
    for xv in (h_lo, h_hi):
        ax.axvline(xv, color=colour, lw=1.2, ls=(0, (5, 2)), zorder=1)

    # 曲线上的取样点（空心标记）
    xm = np.arange(np.ceil(xlim[0]), np.floor(xlim[1]) + 1e-9, marker_step)
    idx = [int(np.argmin(np.abs(xx - xv))) for xv in xm]
    ax.plot(xx, w_of_sD(xx), color=curve_colour, lw=1.8, marker=marker,
            markevery=idx, ms=6.5, mfc="white", mec=curve_colour, mew=1.3,
            zorder=3, label=r"权重  $w(s)$")

    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 1.10)
    ax.set_xticks(xticks)
    ax.set_yticks([0.0, 0.2, 0.5, 0.8, 1.0])
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"归一化距离  $s/D$",
        ylabel=r"权重  $w$")

    handles = [
        plt.Line2D([], [], color=curve_colour, lw=1.8, marker=marker, ms=6.5,
                   mfc="white", mec=curve_colour, mew=1.3, label=r"权重  $w(s)$"),
        Patch(facecolor=colour, alpha=0.3, label=win_label),
    ]
    leg = ax.legend(handles=handles, loc="upper right", frameon=True,
                    fontsize=9.5, handlelength=2.4, borderpad=0.5,
                    labelspacing=0.35, facecolor="white", framealpha=1.0)
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)
    ps.label_panel(ax, tag)


def fig_window(hu, hd, hc):
    """图 3-2：砂土（不对称）与黏土（对称）窗口截断并置。"""
    fig, axs = ps.new_figure(10.0, 4.3, nrows=1, ncols=2)

    # 砂：窗口上下不对称，正方向留出比负方向更宽的余量
    _window_panel(axs[0], -hu, hd, C_SAND, C_SAND, "o",
                  r"砂土窗口  $[-H_u,\;+H_d]$",
                  "(a)", xlim=(-3.0, 5.5), xticks=[-2, 0, 2, 4])
    # 黏：窗口对称，配色沿用深蓝曲线 + 青色窗口带；标记用倒三角
    _window_panel(axs[1], -hc, hc, ps.PALETTE["teal"], ps.PALETTE["navy"], "v",
                  r"黏土窗口  $[-H,\;+H]$",
                  "(b)", xlim=(-4.0, 4.0), xticks=[-4, -2, 0, 2, 4])

    fig.tight_layout()
    ps.save(fig, OUT_WIN, bbox=None)
    plt.close(fig)


def main():
    sand, clay = cases()
    hu, hd, hc = sand["Hu"], sand["Hd"], clay["H"]

    fig_kernel()
    fig_window(hu, hd, hc)

    # ------------------------------------------------ 数值表
    eq = mass_single_side(1e4)                    # ∫₀^∞ w dξ（单位 a）
    rows = []
    for D in D_LIST:
        a = D / 2
        rows.append(dict(
            D=D, a=a,
            half_width_over_D=0.6524,
            w_at_0p5D=float(P.boussinesq_weight(0.5 * D, a)),
            w_at_1D=float(P.boussinesq_weight(1.0 * D, a)),
            w_at_2D=float(P.boussinesq_weight(2.0 * D, a)),
            eq_half_width_over_D=2.0 * eq / 2.0))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    loss = 1.0 - (mass_single_side(2 * hu) + mass_single_side(2 * hd)) / 4.0
    loss_c = 1.0 - 2.0 * mass_single_side(2 * hc) / 4.0
    w_hu, w_hd, w_hc = (float(w_of_sD(hu)), float(w_of_sD(hd)),
                        float(w_of_sD(hc)))

    print(f"[kernel] a = D/2；w = 0.5 于 s = 0.6524 D；"
          f"w(1D) = {rows[0]['w_at_1D']:.4f}、w(2D) = {rows[0]['w_at_2D']:.4f}")
    print(f"[kernel] 单侧核质量 ∫₀^∞ w ds = {eq:.4f} a ⇒ 等效半宽 = {eq:.4f} a = {eq:.3f} D")
    print(f"[kernel] 砂窗口（φ′=35°、q_c=10 MPa、p′₀=113 kPa）："
          f"H_u = {hu:.2f} D、H_d = {hd:.2f} D、ζ = {sand['zeta']:.2f}")
    print(f"[kernel] 黏窗口（μ=0.30、v=2.0、κ=0.05、R₀=1.01）："
          f"H = {hc:.2f} D、c/a = {clay['c_a']:.2f}")
    print(f"[kernel] 截断权重：砂 {w_hu:.3f} / {w_hd:.3f}，黏 {w_hc:.3f}")
    print(f"[kernel] 截断质量损失：砂 {loss * 100:.1f}%，黏 {loss_c * 100:.1f}%")
    print(f"[kernel] 已保存 → {OUT}")
    print(f"[kernel] 已保存 → {OUT_WIN}")


if __name__ == "__main__":
    main()
