"""
1_method/plot_chi_phi.py — 破坏区尺度因子 χ 随内摩擦角 φ 的关系。

几何来源见 `methods/prandtl.py`：χ(φ) = d_d(φ) / d_d(30°)，d_d 为 Prandtl
对数螺旋滑裂面的最大竖向深度。

面板：
    (a) χ(φ) 连续曲线（本文几何）与原硬编码四点表的对比
    (b) 破坏区竖向深度 d_d/D 与水平延伸 L/D 随 φ 的变化

输出 2Output/02_本文卷积核/
    Fig_chi_phi.svg
    chi_phi_table.csv
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods import plot_style as ps
from methods import prandtl as PR
from methods import proposed as P

OUT_DIR = os.path.join("2Output", "02_本文卷积核")
OUT_FIG = os.path.join(OUT_DIR, "Fig_chi_phi.svg")
OUT_CSV = os.path.join(OUT_DIR, "chi_phi_table.csv")

PHI_SHOW = np.linspace(20.0, 45.0, 501)
PHI_MARK = (25.0, 30.0, 35.0, 40.0)
# 2026-10-22 之前硬编码在 proposed.py 的四点表（d_d 误算为 h + r₁sin(45°−φ/2)，
# 把楔形深 h 重复计入），仅作为对照曲线保留
OLD_TABLE = {25.0: 0.87, 30.0: 1.00, 35.0: 1.17, 40.0: 1.40}


def main():
    ps.set_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, axs = ps.new_figure(10.0, 5.0, nrows=1, ncols=2)

    chi = np.array([PR.chi_from_phi(p) for p in PHI_SHOW])
    d_d = np.array([PR.d_developing(p) for p in PHI_SHOW])
    L_h = np.array([PR.spiral_geometry(p)["l_max"] for p in PHI_SHOW])

    # ---------------- (a) χ(φ) ----------------
    ax = axs[0]
    ax.axvspan(25.0, 40.0, color="#EDEDED", lw=0, zorder=0)
    ax.plot(PHI_SHOW, chi, "-", color=ps.PALETTE["navy"], lw=1.8,
            label="本文几何（Prandtl 对数螺旋）")
    old_phi = sorted(OLD_TABLE)
    ax.plot(old_phi, [OLD_TABLE[p] for p in old_phi], "--s",
            color=ps.PALETTE["red"], lw=1.3, ms=5, mfc="none", mew=1.3,
            label="原散点表")

    ax.axhline(1.0, color=ps.PALETTE["grey"], lw=0.9, ls=":", zorder=0)
    ax.axvline(30.0, color=ps.PALETTE["grey"], lw=0.9, ls=":", zorder=0)
    for p in PHI_MARK:
        c = PR.chi_from_phi(p)
        ax.plot([p], [c], "o", color=ps.PALETTE["navy"], ms=5.5, zorder=5)
        dy = 10 if p <= 30 else -16
        dx = -4 if p <= 30 else (6 if p < 40 else -8)
        ax.annotate(f"{c:.2f}", (p, c), textcoords="offset points",
                    xytext=(dx, dy), fontsize=9, ha="center",
                    fontname=ps.FONT_EN, color=ps.PALETTE["navy"])

    ax.set_xlim(20.0, 45.0)
    ax.set_ylim(0.6, 2.0)
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel="内摩擦角  φ  (°)", ylabel="破坏区尺度因子  χ")
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    ps.label_panel(ax, "(a)")

    # ---------------- (b) 破坏区尺寸 ----------------
    ax = axs[1]
    ax.plot(PHI_SHOW, d_d, "-", color=ps.PALETTE["navy"], lw=1.8,
            label=r"$d_d/D$")
    ax.plot(PHI_SHOW, L_h, "--", color=ps.PALETTE["teal"], lw=1.6,
            label=r"$L/D$")
    for p in PHI_MARK:
        g = PR.spiral_geometry(p)
        ax.plot([p], [g["d_max"]], "o", color=ps.PALETTE["navy"], ms=5.5)
    ax.annotate(rf"$d_d={PR.d_developing(30.0):.2f}D$",
                xy=(30.0, PR.d_developing(30.0)),
                xytext=(20.8, 2.55), fontsize=10,
                arrowprops=dict(arrowstyle="->", lw=0.9,
                                color=ps.PALETTE["grey"]))

    ax.set_xlim(20.0, 45.0)
    ax.set_ylim(0.0, 4.4)
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel="内摩擦角  φ  (°)", ylabel="破坏区尺寸  /  D")
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    ps.label_panel(ax, "(b)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG, bbox=None)
    plt.close(fig)

    # ---------------- 表格与摘要 ----------------
    rows = []
    for p in PHI_SHOW[::25]:
        g = PR.spiral_geometry(p)
        rows.append({"phi_deg": round(float(p), 2),
                     "chi": round(PR.chi_from_phi(p), 4),
                     "d_d_over_D": round(g["d_max"], 4),
                     "L_over_D": round(g["l_max"], 4),
                     "xi_max": round(PR.xi_max_from_phi(p), 4)})
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("[chi-phi] φ=30° 锚定：d_d = "
          f"{PR.d_developing(30.0):.3f}D，ξ_max = {PR.xi_max_from_phi(30.0):.3f}")
    print(f"{'φ':>5} {'d_d/D':>7} {'χ(新)':>7} {'χ(旧表)':>8} {'偏差':>7}")
    for p in PHI_MARK:
        new = PR.chi_from_phi(p)
        old = OLD_TABLE.get(float(p), float("nan"))
        print(f"{p:5.0f} {PR.d_developing(p):7.3f} {new:7.3f} {old:8.2f} "
              f"{(old - new) / new * 100:+6.1f}%")
    print(f"[chi-phi] 保存 → {OUT_FIG}\n[chi-phi] 保存 → {OUT_CSV}")


if __name__ == "__main__":
    main()
