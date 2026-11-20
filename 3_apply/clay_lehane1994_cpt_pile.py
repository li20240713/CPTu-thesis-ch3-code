"""
3_apply/clay_lehane1994_cpt_pile.py — 图 2：Lehane (1994) 黏土场地本文方法 vs 现有文献方法。

数据
----
    0Data/Lehane_1994/Lehane1994.xlsx
    qc 剖面（depth3/qc 列，⚠ 原始采样间距 ≈ 0.18 m，大于核窗口，
    对比前线性插值到 0.005 m）；实测桩端阻力 qb 取 (qb1+qb2)/2（kPa → MPa）：
    qb2 先线性插值到 qb1 的深度网格（两端差 <0.01 m，按最近值延拓），
    **不再把 qb1/qb2 纵向拼接**（2026-11-20 更正）。
    D = 0.102 m，闭合桩。

六方法正式口径（α 按各方法原配文献，同 other_tl2025_cpt_pile.py）
--------------------------------------------------------------
    Koppejan    α = 0.70；LCPC α = ICP-05（随桩径）；de Boorder α = 0.74；
    De Beer 不乘 α；T&L2025 α = 0.70；
    本文（理论窗口）：黏土 α = α_LCPC(D) = 1−0.5·log10(D/36mm)（2026-11-10 定），
    砂土 0.70。

⚠ 适用域说明：Lehane 场地为黏土（不排水条件），χ(φ) 的 Prandtl 机构
   定义于砂土排水承载力；本文方法此处为 χ=1 无参数基线外推，
   图注/正文应注明这是方法适用边界之外的检验。

面板（1×2，10×5 英寸）
------------------------
    (a) 预测曲线对比（qc 浅灰细线 + 六方法 + 实测 qb 红空心圆），横轴 0–0.55 MPa
        本文方法深蓝实线 lw 2.0，其余 1.1–1.2；qc lw 0.8
    (b) 预测–实测 1:1 对数分布（六方法），横纵轴均 0.1–0.6 MPa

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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_kernel as P
from methods import prop_window as W
from methods import koppejan as K, lcpc as L, de_border as B, de_beer as DB
from methods.utils import predict_qp as scan_cone

OUT_FIG = paths.output("05_工程应用", "Fig_clay_lehane1994_cpt_pile.svg")
OUT_CSV = paths.generated("validation", "Lehane_metrics.csv")

ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
# 本文 α 由 W.proposed_* 按土性自动取（黏土 α_LCPC(D)、砂土 0.70），
# 见 methods/prop_kernel.alpha_for；下方常量仅用于五文献方法。
D_LEHANE = 0.102
STEP = 0.05
XA_LIM = (0.0, 0.55)           # (a) 横轴范围（MPa），用户 2026-11-02 指定
XB_LIM = (0.1, 0.6)            # (b) 1:1 对数图横纵轴范围（MPa）
ZA_LIM = (0.0, 6.0)            # (a) 深度轴范围（m），浅在上
ZA_TICK = 2.0                  # (a) 深度刻度间隔（m）
LEG_FRAME_LW = 1.5             # 图例边框线宽（两图一致，黑色）
FONT_CN = FontProperties(family="SimSun", size=10, math_fontfamily="stix")

METHODS = [
    ("koppejan",  r"$\mathrm{Koppejan}$法",    "#088395", "--",  1.2, "s"),
    ("lcpc",      r"$\mathrm{LCPC}$法",        "#E8A33D", "-.",  1.2, "^"),
    ("de_border", r"$\mathrm{de\,Boorder}$法", "#6B4C9A", "--",  1.1, "D"),
    ("de_beer",   r"$\mathrm{De\,Beer}$法",    "#7f7f7f", ":",   1.2, "v"),
    ("tl2025",    r"$\mathrm{T&L2025}$法",    "#C0504D", "-.",  1.1, "*"),
    ("proposed",  "本文方法",                  "#1C4D8D", "-",   2.0, "o"),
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
    # De Beer 的 σ′v 用场地应力，Step 2 重度为水位以下 γ′ = 18.5 − 9.81
    zz, qb = DB.de_beer_profile(z, qc, D, z_range=z_range,
                                sigma_v_eff=W.sigma_v_clay_lehane1994(z),
                                gamma_step2=18.5 - 9.81)
    out.append(("de_beer", zz, qb))
    zz, qa = scan_cone(qc, z, D, "tl2018", z_range=z_range)
    out.append(("tl2025", zz, ALPHA_TL2025 * qa))
    zz, qp = W.proposed_curves(z, qc, D, "clay",
                               W.sigma_v_clay_lehane1994,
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
    # bias / MAPE 统一为相对误差百分比：mean[(pred−obs)/obs]·100%
    return dict(n=n,
                RMSE=float(np.sqrt(np.mean(err ** 2))),
                bias=float(np.mean(err / yt) * 100.0),
                MAPE=float(np.mean(np.abs(err / yt))) * 100.0,
                R2=float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else np.nan)


def load_lehane():
    """qc 插值到 0.005 m；实测 qb 取 (qb1+qb2)/2，kPa → MPa。

    qb1/qb2 深度不完全重合（32 vs 30 点，端点差 <0.01 m），故先把 qb2
    插值到 qb1 的深度网格再逐点平均；不再纵向拼接成 62 点。
    """
    d = pd.read_excel(paths.data("Lehane_1994", "Lehane1994.xlsx"))
    zq = d["depth3"].dropna().values
    qq = d.loc[d["depth3"].notna(), "qc"].values / 1000.0
    o = np.argsort(zq)
    zq, qq = zq[o], qq[o]
    grid = np.arange(zq.min(), zq.max() + 1e-9, 0.005)
    qc_i = np.interp(grid, zq, qq)

    b1 = d[["depth1", "qb1"]].dropna().sort_values("depth1")
    b2 = d[["depth2", "qb2"]].dropna().sort_values("depth2")
    zm = b1["depth1"].to_numpy(float)
    qb1 = b1["qb1"].to_numpy(float)
    z2 = b2["depth2"].to_numpy(float)
    qb2 = b2["qb2"].to_numpy(float)
    # 端点外用最近实测值（差 <0.01 m），避免引入 NaN 或额外外推假设
    qb2_i = np.interp(zm, z2, qb2, left=qb2[0], right=qb2[-1])
    qm = 0.5 * (qb1 + qb2_i) / 1000.0
    return grid, qc_i, zm, qm


def main():
    z, qc, zm, qm = load_lehane()
    z_range = (float(zm.min()), float(zm.max()))
    D = D_LEHANE

    fig, (ax_a, ax_b) = ps.new_figure(10, 5, nrows=1, ncols=2)

    # ---------------- (a) 曲线对比 ----------------
    ax_a.plot(qc, z, color="#C8C8C8", lw=0.8, label=r"实测 $q_c$", zorder=1)
    for key, zz, qp in method_curves(z, qc, D, z_range):
        label, color, ls, lw, _ = STYLE[key]
        m = np.isfinite(qp)
        ax_a.plot(qp[m], zz[m], ls=ls, color=color, lw=lw, label=label,
                  zorder=3)
    ax_a.plot(qm, zm, linestyle="none", marker="o", markersize=3.2,
              markerfacecolor="none", markeredgecolor="red",
              markeredgewidth=1.0, label=r"实测 $q_b$", zorder=5)
    ax_a.set_xlim(XA_LIM)   # 0–0.55 MPa：qc 峰 1.6（浅层硬壳）被裁掉，突出曲线差异
    ax_a.set_xlabel(r"桩端阻力 $q_b$ ($\mathrm{MPa}$)", fontsize=10,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_a.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=10,
                    fontname=ps.FONT_CN, labelpad=7)
    ps.apply_base_style(ax_a, invert_y=True, add_tip_label=False)
    # 刻度字号统一到 10（apply_base_style 内部为 12，与轴标签 10 不齐）
    ax_a.tick_params(axis="both", which="major", labelsize=10)
    ax_a.set_ylim(ZA_LIM[1], ZA_LIM[0])                      # 深度 0–6 m，浅在上
    ax_a.set_yticks(np.arange(ZA_LIM[0], ZA_LIM[1] + 1e-9, ZA_TICK))

    # 桩径标注：右上角，无背景无边框（数据始于 0.55 m，顶部空带可放）
    ax_a.text(0.97, 0.97, f"$D={D * 1000:.0f}$ $\\mathrm{{mm}}$",
              transform=ax_a.transAxes, fontsize=10, fontproperties=FONT_CN,
              ha="right", va="top")

    leg = ax_a.legend(loc="lower right", frameon=True, prop=FONT_CN,
                      fontsize=9, borderpad=0.55, labelspacing=0.35,
                      handlelength=2.0, framealpha=1.0, facecolor="white",
                      edgecolor="black")
    leg.get_frame().set_linewidth(LEG_FRAME_LW)
    leg.get_frame().set_edgecolor("black")
    ps.label_panel(ax_a, "(a)")

    # ---------------- (b) 1:1 对数 ----------------
    rows = []
    for key, zz, qp in method_curves(z, qc, D, z_range):
        label, color, _, _, mk = STYLE[key]
        yp = np.interp(zm, zz, qp)
        m = np.isfinite(yp) & np.isfinite(qm)
        # 每隔 3 点取一个画散点，避免点过密；指标仍用全部点
        ax_b.plot(qm[m][::3], yp[m][::3], linestyle="none", marker=mk,
                  markersize=4.0,
                  markerfacecolor="none", markeredgecolor=color,
                  markeredgewidth=1.0, label=label, zorder=4)
        rows.append(dict(method=label, **metrics(qm[m], yp[m])))

    lo, hi = XB_LIM               # 固定 0.1–0.6，放大数据区、减少空白
    ref = np.logspace(np.log10(lo), np.log10(hi), 200)
    ax_b.fill_between(ref, ref * 0.75, ref * 1.25, color="grey", alpha=0.13,
                      lw=0, zorder=1)
    ax_b.plot(ref, ref, "-", color="black", lw=1.0,
              label=r"$\mathrm{1:1}$ 线", zorder=2)
    ax_b.plot(ref, ref * 1.25, "--", color="grey", lw=0.8,
              label=r"$\mathrm{\pm25\%}$ 误差带", zorder=2)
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
    # 对数轴刻度改成 0.1 / 0.2 / 0.3 这类小数写法，不用 10^-1 科学计数
    _tk = np.arange(lo, hi + 1e-9, 0.1)
    for _ax in (ax_b.xaxis, ax_b.yaxis):
        _ax.set_major_locator(FixedLocator(_tk))
        _ax.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        _ax.set_minor_locator(NullLocator())
    leg = ax_b.legend(loc="upper left", frameon=True, prop=FONT_CN,
                      fontsize=8.5, borderpad=0.5, labelspacing=0.3,
                      handlelength=1.8, framealpha=1.0, facecolor="white",
                      edgecolor="black")
    leg.get_frame().set_linewidth(LEG_FRAME_LW)
    leg.get_frame().set_edgecolor("black")
    ps.label_panel(ax_b, "(b)")

    fig.tight_layout(pad=1.2, w_pad=1.8)
    ps.save(fig, OUT_FIG, dpi=300, bbox="tight")
    print(f"已保存 {OUT_FIG}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")
    for r in rows:
        print(f"  {r['method']:<22s} n={r['n']:3d}  RMSE={r['RMSE']:.3f}  "
              f"bias={r['bias']:+.1f}%  MAPE={r['MAPE']:.1f}%  R2={r['R2']:.3f}")

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "clay_lehane1994_cpt_pile.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)


if __name__ == "__main__":
    ps.set_style()
    main()
