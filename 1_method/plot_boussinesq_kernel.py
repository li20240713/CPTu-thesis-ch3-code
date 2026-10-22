"""
1_method/plot_boussinesq_kernel.py — 本文方法卷积核形状（Boussinesq 弹性加权）。

两个面板：
    (a) 尺度：旧核（ρ=1，锥径尺度，半高宽 0.14 D）与 Boussinesq 核（χ=0.87/1.00/1.40）
    (b) 非对称：κ = a_s/a_eff = 0.5 / 1.0 / 2.0（χ=1）

横轴统一为 z/D（相对桩端的物理距离，正=桩端以下），纵轴为峰值归一化权重。
输出 2Output/02_本文卷积核/Fig_Boussinesq_kernel.svg
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods import plot_style as ps
from methods import proposed as P
from methods import proposed_legacy as L
from methods.utils import DC_STANDARD

OUT = os.path.join("2Output", "02_本文卷积核", "Fig_Boussinesq_kernel.svg")
D = 0.40                      # 作图用桩径 (m)
Z = np.linspace(-3.0, 3.0, 2401) * D   # 物理距离 (m)


def main():
    ps.set_style()
    fig, axs = ps.new_figure(7.4, 4.2, nrows=1, ncols=2)

    # ---------------- (a) 尺度 ----------------
    ax = axs[0]
    w_old = L.proposed_kernel(Z / DC_STANDARD, rho=1.0, normalize="tip")
    ax.plot(Z / D, w_old, color=ps.PALETTE["grey"], ls="--", lw=1.5,
            label=r"Legacy kernel ($\rho=1$)")
    for chi, key in zip((0.87, 1.00, 1.40), ("teal", "navy", "red")):
        ax.plot(Z / D, P.proposed_kernel(Z, D, chi=chi, normalize="tip"),
                color=ps.PALETTE[key], lw=1.7,
                label=rf"Boussinesq ($\chi$={chi:.2f})")
    ax.set_ylim(0.0, 1.08)
    ax.set_xlim(-2.5, 2.5)
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"Distance from pile tip  $z/D$",
        ylabel=r"Normalized weight  $w/w_0$")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ps.label_panel(ax, "(a)")

    # ---------------- (b) 非对称 ----------------
    ax = axs[1]
    for kappa, key in zip((2.0, 1.0, 0.5), ("amber", "navy", "teal")):
        ax.plot(Z / D, P.proposed_kernel(Z, D, chi=1.0, kappa=kappa,
                                         normalize="tip"),
                color=ps.PALETTE[key], lw=1.7,
                label=rf"$\kappa$={kappa:.1f}")
    ax.axhline(0.5, color=ps.PALETTE["grey"], lw=0.8, ls=":", zorder=0)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlim(-2.5, 2.5)
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"Distance from pile tip  $z/D$",
        ylabel=r"Normalized weight  $w/w_0$")
    ax.legend(loc="upper right", frameon=True, fontsize=9,
              title=r"$a_s=\kappa\,a_{\rm eff}$", title_fontsize=9)
    ps.label_panel(ax, "(b)")

    ps.save(fig, OUT)
    plt.close(fig)

    # 数值摘要
    up, dn = P.kernel_extent(D, chi=1.0, kappa=1.0)
    zz = np.linspace(0, 2.5, 200001)
    ww = P.boussinesq_weight(zz, P.a_effective(D, 1.0))
    half = zz[np.argmin(np.abs(ww - 0.5))]
    eq = float(np.trapz(ww, zz))
    print(f"[kernel] a_eff = {P.a_effective(D,1.0):.3f} m, extent = ±{up:.3f} m "
          f"({up/D:.2f} D)")
    print(f"[kernel] 半高宽 = {half:.3f} m = {half/D:.3f} D；"
          f"等效半宽 = {eq:.3f} m = {eq/D:.3f} D")
    print(f"[kernel] 保存 → {OUT}")


if __name__ == "__main__":
    main()
