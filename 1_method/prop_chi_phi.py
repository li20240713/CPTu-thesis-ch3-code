"""
1_method/prop_chi_phi.py — 破坏区尺度因子 χ 随内摩擦角 φ 的关系。

几何来源见 `methods/prop_prandtl.py`：χ(φ) = a_eff(φ) / a_eff(30°)，
a_eff(φ) ≡ d_d^P(φ)/ξ_max 为 Prandtl 对数螺旋滑裂面最大竖向深度 d_d^P 除以
锚定常数 ξ_max = 3.1706（由 a_eff(30°) = D/2 确定）。因二者只差常数，
χ 亦可写成深度比 d_d^P(φ)/d_d^P(30°)，数值恒等。

面板：
    (a) χ(φ) 连续曲线（本文几何，Prandtl 对数螺旋），标注 φ = 25/30/35/40° 取值
    (b) 核的上下作用范围：下侧发展距离 d_d/D 与上侧感知距离 η·d_d/D 随 φ 的变化。
        纵轴为距桩端的距离（向下为正，0 = 桩端），故上侧落在负半轴。
        ⚠ 横向（水平）延伸 L/D 不再画出：核只沿深度方向加权，与横向尺寸无关。

输出
    图  2Output/02_本文卷积核/Fig_prop_chi_phi.svg（图 5b）
    数据 0Data/generated/method_geometry/chi_phi_table.csv

字体约定：字母（变量符号）一律斜体，走 mathtext；中文非公式部分走 SimSun。
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_prandtl as PR
from methods import prop_kernel as P

OUT_FIG = paths.output("02_本文卷积核", "Fig_prop_chi_phi.svg")
OUT_CSV = paths.generated("method_geometry", "chi_phi_table.csv")

PHI_SHOW = np.linspace(20.0, 45.0, 501)
PHI_MARK = (25.0, 30.0, 35.0, 40.0)
PHI_BAND = (25.0, 40.0)          # 常用砂土内摩擦角范围（灰带）
# 图例出现"中文 + $公式$"混排时必须显式给单一种中文字体（family 列表不行：
# 混排标签的非公式段只取列表首个字体，无 CJK 则豆腐块；见 2026-10-22 实测）。
# 注意：只对含 $...$ 的图例使用；纯文本图例走默认字体链（TNR 优先），
# 拉丁字母/数字才是 Times New Roman。
LEGEND_CN = FontProperties(family=ps.FONT_CN, size=10, math_fontfamily="stix")


def main():
    ps.set_style()
    fig, axs = ps.new_figure(10.0, 5.0, nrows=1, ncols=2)

    chi = np.array([PR.chi_from_phi(p) for p in PHI_SHOW])
    d_d = np.array([PR.d_developing(p) for p in PHI_SHOW])
    L_h = np.array([PR.spiral_geometry(p)["l_max"] for p in PHI_SHOW])

    # ---------------- (a) χ(φ) ----------------
    ax = axs[0]
    ax.axvspan(*PHI_BAND, color="#EDEDED", lw=0, zorder=0)
    ax.plot(PHI_SHOW, chi, "-", color=ps.PALETTE["navy"], lw=1.8)

    ax.axhline(1.0, color=ps.PALETTE["grey"], lw=0.9, ls=":", zorder=0)
    ax.axvline(30.0, color=ps.PALETTE["grey"], lw=0.9, ls=":", zorder=0)
    ax.text(0.985, 1.0, r"$\chi=1$", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=10, color=ps.PALETTE["grey"])
    ax.text(30.0, 0.02, r"$\varphi=30^\circ$", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=10, color=ps.PALETTE["grey"],
            rotation=90)

    for p in PHI_MARK:
        c = PR.chi_from_phi(p)
        ax.plot([p], [c], "o", color=ps.PALETTE["navy"], ms=5.5, zorder=5)
        dy = 10 if p <= 30 else -16
        dx = -4 if p <= 30 else (6 if p < 40 else -8)
        ax.annotate(f"{c:.2f}", (p, c), textcoords="offset points",
                    xytext=(dx, dy), fontsize=9, ha="center",
                    fontname=ps.FONT_EN, color=ps.PALETTE["navy"])

    ax.text(0.97, 0.06,
            r"$\chi(\varphi)=a_{\mathrm{eff}}(\varphi)\,/\,"
            r"a_{\mathrm{eff}}(30^\circ)$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=11)

    ax.set_xlim(20.0, 45.0)
    ax.set_ylim(0.6, 2.0)
    ps.apply_base_style(
        ax, invert_y=False, add_tip_label=False,
        xlabel=r"内摩擦角 $\varphi$ (°)", ylabel=r"尺度因子 $\chi$")
    ax.legend(
        handles=[Line2D([], [], color=ps.PALETTE["navy"], lw=1.8,
                        label=r"本文几何（$\mathrm{Prandtl}$ 对数螺旋）"),
                 Patch(fc="#EDEDED", ec="none",
                       label=r"常用范围（$25^{\circ}$–$40^{\circ}$）")],
        loc="upper right", bbox_to_anchor=(0.99, 0.99),
        frameon=True, prop=LEGEND_CN)
    ps.label_panel(ax, "(a)")

    # ---------------- (b) 上下作用范围 ----------------
    ax = axs[1]
    # 下侧（developing）：截断距离 ≡ d_d，由 Prandtl 机构唯一给出
    # 上侧（sensing）：= η·d_d；η 无解析解，默认 1.0 由线性保持性（一阶矩 μ₁=0）
    # 确定，桩端尺度上不可辨识（见 methods/prop_kernel.py 与
    # 5_parameter_analysis/clay_randolph2004_cpt_linearity.py）。此处画 η=1 基线 + η ∈ [0.5, 1.5]
    # 的敏感性带（仅示意偏离 1 的后果，不是标定区间）。
    ax.fill_between(PHI_SHOW, -1.5 * d_d, -0.5 * d_d,
                    color=ps.PALETTE["teal"], alpha=0.15, lw=0,
                    label=r"上侧范围（$\eta=0.5\sim1.5$，待标定）")
    ax.plot(PHI_SHOW, d_d, "-", color=ps.PALETTE["navy"], lw=1.8,
            label=r"下侧发展距离  $d_d/D$")
    ax.plot(PHI_SHOW, -d_d, "--", color=ps.PALETTE["teal"], lw=1.6,
            label=r"上侧感知距离  $\eta d_d/D$")
    ax.axhline(0.0, color="black", lw=1.2, zorder=3)
    for p in PHI_MARK:
        ax.plot([p], [PR.d_developing(p)], "o", color=ps.PALETTE["navy"],
                ms=5.5, zorder=5)
    ax.annotate(rf"$d_d={PR.d_developing(30.0):.2f}D$",
                xy=(30.0, PR.d_developing(30.0)),
                xytext=(20.6, 2.75), fontsize=10,
                arrowprops=dict(arrowstyle="->", lw=0.9,
                                color=ps.PALETTE["grey"]))
    # 注：y 轴已反转（向下为正），故 transAxes 的"上"= 桩端以上
    ax.text(0.40, 0.7, "桩端以上（感知距离）", transform=ax.transAxes,
            fontsize=10, fontname=ps.FONT_CN, ha="center", va="top",
            color=ps.PALETTE["teal"])
    ax.text(0.40, 0.04, "桩端以下（发展距离）", transform=ax.transAxes,
            fontsize=10, fontname=ps.FONT_CN, ha="center", va="bottom",
            color=ps.PALETTE["navy"])
    ax.text(0.02, 0.425, "桩端", transform=ax.transAxes, fontsize=10,
            fontname=ps.FONT_CN, ha="left", va="bottom")

    ax.set_xlim(20.0, 45.0)
    ax.set_ylim(-5.0, 4)
    ps.apply_base_style(
        ax, invert_y=True, add_tip_label=False,
        xlabel=r"内摩擦角 $\varphi$ (°)", ylabel="归一化距离")
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.99),
              frameon=True, fontsize=10, prop=LEGEND_CN)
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
    print(f"{'φ':>5} {'d_d/D':>7} {'L/D':>7} {'χ':>7}")
    for p in PHI_MARK:
        g = PR.spiral_geometry(p)
        print(f"{p:5.0f} {g['d_max']:7.3f} {g['l_max']:7.3f} "
              f"{PR.chi_from_phi(p):7.3f}")
    print(f"[chi-phi] 保存 → {OUT_FIG}\n[chi-phi] 保存 → {OUT_CSV}")


if __name__ == "__main__":
    main()
