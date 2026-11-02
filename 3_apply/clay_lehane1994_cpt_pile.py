"""
3_apply/clay_lehane1994_cpt_pile.py — 图 2：Lehane (1994) 黏土场地本文方法 vs 现有文献方法。

数据
----
    0Data/Lehane_1994/Lehane1994.xlsx
    qc 剖面（depth3/qc 列，⚠ 原始采样间距 ≈ 0.18 m，大于核窗口，
    对比前线性插值到 0.005 m）；实测桩端阻力 qb 取 (qb1+qb2)/2（kPa → MPa）。
    D = 0.102 m，闭合桩。

六方法正式口径（α 按各方法原配文献，同 other_tl2025_cpt_pile.py）
--------------------------------------------------------------
    Koppejan    α = 0.70；LCPC α = ICP-05（随桩径）；de Boorder α = 0.74；
    De Beer 不乘 α；T&L2025 α = 0.70；本文 χ=η=1 基线 α = 0.70。

⚠ 适用域说明：Lehane 场地为黏土（不排水条件），χ(φ) 的 Prandtl 机构
   定义于砂土排水承载力；本文方法此处为 χ=1 无参数基线外推，
   图注/正文应注明这是方法适用边界之外的检验。

面板（1×2，10×5 英寸）
------------------------
    (a) 预测曲线对比（qc 灰线 + 六方法 + 实测 qb 点）
    (b) 预测–实测 1:1 对数分布（六方法）

输出
----
    图   2Output/05_工程应用/Fig_clay_lehane1994_cpt_pile.svg
    数据 0Data/generated/validation/Lehane_metrics.csv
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
from methods import koppejan as K, lcpc as L, de_border as B, de_beer as DB
from methods.utils import predict_qp as scan_cone

OUT_FIG = paths.output("05_工程应用", "Fig_clay_lehane1994_cpt_pile.svg")
OUT_CSV = paths.generated("validation", "Lehane_metrics.csv")

ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
ALPHA_NEN = P.ALPHA_NEN
D_LEHANE = 0.102
STEP = 0.05
FONT_CN = FontProperties(family="SimSun", size=10, math_fontfamily="stix")

METHODS = [
    ("koppejan",  r"$\mathrm{Koppejan}$法",    "#088395", "--",  1.5, "s"),
    ("lcpc",      r"$\mathrm{LCPC}$法",        "#E8A33D", "-.",  1.5, "^"),
    ("de_border", r"$\mathrm{de\,Boorder}$法", "#6B4C9A", "--",  1.3, "D"),
    ("de_beer",   r"$\mathrm{De\,Beer}$法",    "#7f7f7f", ":",   1.5, "v"),
    ("tl2025",    r"$\mathrm{T&L2025}$法",    "#C0504D", "-.",  1.5, "*"),
    ("proposed",  "本文方法",                  "#1C4D8D", "-",   1.8, "o"),
]
STYLE = {m[0]: m[1:] for m in METHODS}


def alpha_icp(D):
    return 1.0 - 0.5 * np.log10(D / 0.036)


def method_curves(z, qc, D, z_range, step=STEP):
    out = []
    zz, qa = K.koppejan_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("koppejan", zz, ALPHA_KOPPEJAN * qa))
    zz, qa = L.lcpc_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("lcpc", zz, alpha_icp(D) * qa))
    zz, qa = B.de_border_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("de_border", zz, ALPHA_DEBORDER * qa))
    zz, qb = DB.de_beer_profile(z, qc, D, z_range=z_range)
    out.append(("de_beer", zz, qb))
    zz, qa = scan_cone(qc, z, D, "tl2018", z_range=z_range)
    out.append(("tl2025", zz, ALPHA_TL2025 * qa))
    zz, qp = P.scan_qp(z, qc, D, alpha=ALPHA_NEN, chi=1.0, eta=1.0,
                       z_range=z_range, step=step)
    out.append(("proposed", zz, qp))
    return out


def metrics(yt, yp):
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    n = int(yt.size)
    if n < 3:
        return dict(n=n, RMSE=np.nan, bias=np.nan, MAPE=np.nan, R2=np.nan)
    err = yp - yt
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    return dict(n=n,
                RMSE=float(np.sqrt(np.mean(err ** 2))),
                bias=float(np.mean(err)),
                MAPE=float(np.mean(np.abs(err / yt))) * 100.0,
                R2=float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else np.nan)


def load_lehane():
    """qc 插值到 0.005 m；实测 qb 取 (qb1+qb2)/2，kPa → MPa。"""
    d = pd.read_excel(paths.data("Lehane_1994", "Lehane1994.xlsx"))
    zq = d["depth3"].dropna().values
    qq = d.loc[d["depth3"].notna(), "qc"].values / 1000.0
    o = np.argsort(zq)
    zq, qq = zq[o], qq[o]
    grid = np.arange(zq.min(), zq.max() + 1e-9, 0.005)
    qc_i = np.interp(grid, zq, qq)

    b1 = d[["depth1", "qb1"]].dropna()
    b2 = (d[["depth2", "qb2"]].dropna()
          .rename(columns={"depth2": "depth1", "qb2": "qb1"}))
    qb = pd.concat([b1, b2]).sort_values("depth1")
    zm = qb["depth1"].values
    qm = qb["qb1"].interpolate().values / 1000.0
    return grid, qc_i, zm, qm


def main():
    z, qc, zm, qm = load_lehane()
    z_range = (float(zm.min()), float(zm.max()))
    D = D_LEHANE

    fig, (ax_a, ax_b) = ps.new_figure(10, 5, nrows=1, ncols=2)

    # ---------------- (a) 曲线对比 ----------------
    ax_a.plot(qc, z, color="#BFBFBF", lw=0.9, label=r"实测 $q_c$", zorder=1)
    for key, zz, qp in method_curves(z, qc, D, z_range):
        label, color, ls, lw, _ = STYLE[key]
        m = np.isfinite(qp)
        ax_a.plot(qp[m], zz[m], ls=ls, color=color, lw=lw, label=label,
                  zorder=3)
    ax_a.plot(qm, zm, linestyle="none", marker="o", markersize=4.5,
              markerfacecolor="none", markeredgecolor="red",
              markeredgewidth=1.1, label=r"实测 $q_b$", zorder=5)
    ax_a.set_xlim(0, 1.8)   # qc 峰值 1.6（浅层硬壳），主体 0–0.6 MPa
    ax_a.set_xlabel(r"桩端阻力 $q_b$ ($\mathrm{MPa}$)", fontsize=10,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_a.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=10,
                    fontname=ps.FONT_CN, labelpad=7)
    ps.apply_base_style(ax_a, invert_y=True, add_tip_label=False)
    # 刻度字号统一到 10（apply_base_style 内部为 12，与轴标签 10 不齐）
    ax_a.tick_params(axis="both", which="major", labelsize=10)

    # 桩径标注（本场地实测 qb 集中在左下，桩径框置于左上网格空白处，避开 (a) 标签与 qc 峰）
    ax_a.text(0.30, 0.97, f"桩径 $D={D * 1000:.0f}$ mm",
              transform=ax_a.transAxes, fontsize=10, fontproperties=FONT_CN,
              ha="left", va="top",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                        edgecolor="0.65", linewidth=0.7, alpha=0.95))

    leg = ax_a.legend(loc="lower right", frameon=True, prop=FONT_CN,
                      fontsize=9, borderpad=0.55, labelspacing=0.35,
                      handlelength=2.0, framealpha=0.95)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax_a, "(a)")

    # ---------------- (b) 1:1 对数 ----------------
    rows = []
    lims = [np.inf, -np.inf]
    for key, zz, qp in method_curves(z, qc, D, z_range):
        label, color, _, _, mk = STYLE[key]
        yp = np.interp(zm, zz, qp)
        m = np.isfinite(yp) & np.isfinite(qm)
        ax_b.plot(qm[m], yp[m], linestyle="none", marker=mk, markersize=4.0,
                  markerfacecolor="none", markeredgecolor=color,
                  markeredgewidth=1.0, label=label, zorder=4)
        rows.append(dict(method=label, **metrics(qm[m], yp[m])))
        lims[0] = min(lims[0], float(np.min(qm[m])), float(np.min(yp[m])))
        lims[1] = max(lims[1], float(np.max(qm[m])), float(np.max(yp[m])))

    lo = 10 ** (np.floor(np.log10(lims[0] * 0.7) * 2) / 2)
    hi = 10 ** (np.ceil(np.log10(lims[1] * 1.4) * 2) / 2)
    ref = np.logspace(np.log10(lo), np.log10(hi), 200)
    ax_b.fill_between(ref, ref * 0.75, ref * 1.25, color="grey", alpha=0.13,
                      lw=0, zorder=1)
    ax_b.plot(ref, ref, "-", color="black", lw=1.0, label="1:1线", zorder=2)
    ax_b.plot(ref, ref * 1.25, "--", color="grey", lw=0.8,
              label=r"±25%误差带", zorder=2)
    ax_b.plot(ref, ref * 0.75, "--", color="grey", lw=0.8, zorder=2)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(lo, hi)
    ax_b.set_ylim(lo, hi)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xlabel(r"实测 $q_b$ ($\mathrm{MPa}$)", fontsize=10,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_b.set_ylabel(r"预测 $q_b$ ($\mathrm{MPa}$)", fontsize=10,
                    fontname=ps.FONT_CN, labelpad=7)
    ps.apply_base_style(ax_b, invert_y=False, add_tip_label=False)
    ax_b.tick_params(axis="both", which="major", labelsize=10)
    leg = ax_b.legend(loc="upper left", frameon=True, prop=FONT_CN,
                      fontsize=8.5, borderpad=0.5, labelspacing=0.3,
                      handlelength=1.8, framealpha=0.95)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax_b, "(b)")

    fig.tight_layout(pad=1.2, w_pad=1.8)
    ps.save(fig, OUT_FIG, dpi=300, bbox="tight")
    print(f"已保存 {OUT_FIG}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")
    for r in rows:
        print(f"  {r['method']:<22s} n={r['n']:3d}  RMSE={r['RMSE']:.3f}  "
              f"bias={r['bias']:+.3f}  MAPE={r['MAPE']:.1f}%  R2={r['R2']:.3f}")


if __name__ == "__main__":
    ps.set_style()
    main()
