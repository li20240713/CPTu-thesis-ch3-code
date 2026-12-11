"""
3_apply/sand_tl2025_cpt_pile.py — T&L2025 场地本文方法 vs 现有文献方法。

2026-11-20：土性标签统一为砂土（层状砂，Forrestdale），脚本由 `other_tl2025_cpt_pile.py`
改名；仍为演示场地，不进 §3 汇总图、不作论文定量依据。

数据
----
    0_Data/T&L2025/qc_raw.xlsx        qc 剖面（136 点，z 3.006–5.462 m）
    0_Data/T&L2025/qp_65mm_raw.xlsx   65 mm 模型桩实测 qp（92 点）
    0_Data/T&L2025/qp_100mm_raw.xlsx  100 mm 模型桩实测 qp（66 点）
    文献与产地见 doc/data_info.md §2，列定义与口径见 0_Data/T&L2025/README.md

六方法正式口径（α 按各方法原配文献）
------------------------------------
    Koppejan    下 0.7D–4D 最小路径 + 上 8D      α = 0.70（NEN 9997-1 打入桩）
    LCPC        ±1.5D 剔极值                     α = ICP-05：1−0.5·log10(D/36mm)
    de Boorder  阻尼余弦 × 刚度比                α = 0.74（Alternative 含残余）
    De Beer     五步逐层修正                     不乘 α（输出即 qb）
    T&L2025     锥尺度滤波                       α = 0.70
    本文        理论窗口（砂土，层状砂剖面）        α = 0.70（砂土口径；黏土改 α_LCPC(D)）

面板（2×2，10×10 英寸）
------------------------
    (a) 65 mm  预测曲线对比（qc 灰线 + 六方法 + 实测点）
    (b) 65 mm  预测–实测 1:1 对数分布（六方法）
    (c) 100 mm 预测曲线对比
    (d) 100 mm 预测–实测 1:1 对数分布

输出
----
    图   5_Output/05_engineering_application/Fig_sand_tl2025_cpt_pile.svg
    数据 0_Data/generated/validation/TL2025_metrics.csv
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
from methods import prop_window as W
from methods import koppejan as K, lcpc as L, de_border as B, de_beer as DB
from methods.m00_format.utils import predict_qp as scan_cone          # 锥尺度法统一入口

OUT_FIG = paths.output("05_engineering_application", "Fig_sand_tl2025_cpt_pile.svg")
OUT_CSV = paths.generated("validation", "TL2025_metrics.csv")

ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
# 本文 α 由 W.proposed_* 按土性自动取（黏土 α_LCPC(D)、砂土 0.70），
# 见 methods/prop_kernel.alpha_for；下方常量仅用于五文献方法。
Z_RANGE = (3.0, 4.9)          # 应用窗，沿用原 predict_qp.py（Fig15）口径（该脚本已归档）
STEP = 0.05
FONT_CN = FontProperties(family="SimSun", size=10, math_fontfamily="stix")

LOG_LIM = (1.0, 100.0)          # 1:1 面板两轴统一范围（从 10^0=1 到 100）
LOG_TICKS_X = [1.0, 10.0, 100.0]
LOG_TICKS_Y = [1.0, 10.0, 100.0]

# 六方法样式：key, 图例, 颜色, 线型, 线宽, 散点 marker
METHODS = [
    ("koppejan",  r"$\mathrm{Koppejan}$法",    "#088395", "--",  1.5, "s"),
    ("lcpc",      r"$\mathrm{LCPC}$法",        "#E8A33D", "-.",  1.5, "^"),
    ("de_border", r"$\mathrm{de\,Boorder}$法", "#6B4C9A", "--",  1.3, "D"),
    ("de_beer",   r"$\mathrm{De\,Beer}$法",    "#7f7f7f", ":",   1.5, "v"),
    ("tl2025",    r"$\mathrm{T&L2025}$法",    "#C0504D", "-.",  1.5, "*"),
    ("proposed",  "本文方法",                  "#1C4D8D", "-",   1.8, "o"),
]
STYLE = {m[0]: m[1:] for m in METHODS}


def method_curves(z, qc, D, z_range=Z_RANGE, step=STEP):
    """六方法预测曲线，统一 qp = α·qc,avg（De Beer 已含折减）。"""
    out = []
    zz, qa = K.koppejan_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("koppejan", zz, ALPHA_KOPPEJAN * qa))
    zz, qa = L.lcpc_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("lcpc", zz, P.alpha_lcpc(D) * qa))
    zz, qa = B.de_border_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("de_border", zz, ALPHA_DEBORDER * qa))
    # 砂土默认应力口径：De Beer 的 σ′v 与 Step 2 重度同本文默认（γ′ = 17 kN/m³）
    zz, qb = DB.de_beer_profile(z, qc, D, z_range=z_range,
                                sigma_v_eff=W.sigma_v_default(z),
                                gamma_step2=17.0)
    out.append(("de_beer", zz, qb))
    zz, qa = scan_cone(qc, z, D, "tl2018", z_range=z_range)
    out.append(("tl2025", zz, ALPHA_TL2025 * qa))
    # 砂土窗口（层状砂剖面）：本场地不进汇总图、不作论文定量依据（见 data_info）
    zz, qp = W.proposed_curves(z, qc, D, "sand", W.sigma_v_default,
                               z_range=z_range, step=step)
    out.append(("proposed", zz, qp))
    return out


def metrics(yt, yp):
    """R² 用 1−SS_res/SS_tot（以实测均值为基准）。"""
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    n = int(yt.size)
    if n < 3:
        return dict(n=n, RMSE=np.nan, bias=np.nan, MAPE=np.nan, R2=np.nan)
    err = yp - yt
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    # bias / MAPE 统一为相对误差百分比：mean[(pred−obs)/obs]·100%
    return dict(
        n=n,
        RMSE=float(np.sqrt(np.mean(err ** 2))),
        bias=float(np.mean(err / yt) * 100.0),
        MAPE=float(np.mean(np.abs(err / yt))) * 100.0,
        R2=float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else np.nan,
    )


# ---------------------------------------------------------------- 加载层
def load_tl2025():
    qc_df = pd.read_excel(paths.data("T&L2025", "qc_raw.xlsx"))
    z, qc = qc_df["depth_m"].values, qc_df["qc_MPa"].values
    out = []
    for tag, f, col, D in [("65mm", "qp_65mm_raw.xlsx", "qp_65mm_MPa", 0.065),
                           ("100mm", "qp_100mm_raw.xlsx", "qp_100mm_MPa", 0.100)]:
        dm = pd.read_excel(paths.data("T&L2025", f))
        out.append((tag, z, qc, dm["depth_m"].values, dm[col].values, D))
    return out


# ---------------------------------------------------------------- 绘图层
def style_profile_axes(ax):
    ax.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)


def panel_curves(ax, z, qc, zm, qm, D, marker, tag):
    """曲线对比面板：qc 蓝实线 + 六方法（线型+marker，与 1:1 面板对应）+ 实测点。"""
    ax.plot(qc, z, color="blue", lw=1.0, label=r"实测 $q_c$", zorder=1)
    curves = method_curves(z, qc, D)
    for key, zz, qp in curves:
        label, color, ls, lw, mk = STYLE[key]
        m = np.isfinite(qp)
        ax.plot(qp[m], zz[m], ls=ls, color=color, lw=lw, marker=mk,
                mfc="none", mec=color, mew=0.9, ms=4.5, markevery=2,
                label=label, zorder=3)
    mask = (zm >= Z_RANGE[0]) & (zm <= Z_RANGE[1])
    ax.plot(qm[mask], zm[mask], marker, mfc="none", mec="red", mew=1.1,
            ms=4.5, label=r"实测 $q_p$", zorder=5, ls="none")
    ax.set_xlabel(r"桩端阻力 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    style_profile_axes(ax)
    # y 轴已反转（深度向下增大），故 set_ylim 传 (下界, 上界) 的反向序
    ax.set_ylim(5.5, 2.5)
    ax.set_yticks(np.arange(2.5, 5.5 + 1e-9, 0.5))
    ax.set_xlim(0, 80)
    ax.set_xticks(np.arange(0, 80 + 1e-9, 20))
    leg = ax.legend(loc="upper right", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ax.text(0.97, 0.04, tag, transform=ax.transAxes, fontsize=12,
            ha="right", va="bottom", fontproperties=FONT_CN)


def panel_one2one(ax, z, qc, zm, qm, D, tag, leg_loc="lower right"):
    """1:1 对数面板：六方法逐实测点预测–实测散点 + 1:1 线 + ±25% 带。"""
    curves = method_curves(z, qc, D)
    rows = []
    for key, zz, qp in curves:
        label, color, _, _, mk = STYLE[key]
        yp = np.interp(zm, zz, qp)
        m = np.isfinite(yp) & np.isfinite(qm) & (zm >= Z_RANGE[0]) & (zm <= Z_RANGE[1])
        ax.plot(qm[m], yp[m], mk, mfc="none", mec=color, mew=1.0, ms=4.0,
                markevery=2, label=label, ls="none", zorder=4)
        mt = metrics(qm[m], yp[m])
        rows.append(dict(diameter=tag, method=label, **mt))

    ref = np.logspace(np.log10(LOG_LIM[0]), np.log10(LOG_LIM[1]), 200)
    ax.fill_between(ref, ref * 0.75, ref * 1.25, color="grey", alpha=0.13,
                    lw=0, zorder=1)
    ax.plot(ref, ref, "-", color="black", lw=1.0, label=r"$\mathrm{1:1}$线", zorder=2)
    ax.plot(ref, ref * 1.25, "--", color="grey", lw=0.8,
            label=r"$\mathrm{\pm25\%}$误差带", zorder=2)
    ax.plot(ref, ref * 0.75, "--", color="grey", lw=1.0, zorder=2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*LOG_LIM)
    ax.set_ylim(*LOG_LIM)
    ax.set_xticks(LOG_TICKS_X)
    ax.set_yticks(LOG_TICKS_Y)
    ax.set_xlabel(r"实测 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ax.set_ylabel(r"预测 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    ax.set_aspect("equal", adjustable="box")
    leg = ax.legend(loc=leg_loc, frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(2.0)
    return rows


def main():
    cases = load_tl2025()
    all_rows = []

    fig, axs = ps.new_figure(10, 10, nrows=2, ncols=2)
    (ax_a, ax_b), (ax_c, ax_d) = axs

    panel_curves(ax_a, *cases[0][1:3], cases[0][3], cases[0][4],
                 cases[0][5], "o", r"$\mathrm{65\,mm}$")
    ps.label_panel(ax_a, "(a)")
    rows = panel_one2one(ax_b, *cases[0][1:3], cases[0][3], cases[0][4],
                         cases[0][5], "65mm", leg_loc="lower right")
    all_rows += rows
    ps.label_panel(ax_b, "(b)")

    panel_curves(ax_c, *cases[1][1:3], cases[1][3], cases[1][4],
                 cases[1][5], "^", r"$\mathrm{100\,mm}$")
    ps.label_panel(ax_c, "(c)")
    rows = panel_one2one(ax_d, *cases[1][1:3], cases[1][3], cases[1][4],
                         cases[1][5], "100mm")
    all_rows += rows
    ps.label_panel(ax_d, "(d)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG, dpi=300, bbox=None)
    print(f"已保存 {OUT_FIG}")

    pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")
    for r in all_rows:
        print(f"  {r['diameter']:>6s}  {r['method']:<22s} n={r['n']:3d} "
              f"RMSE={r['RMSE']:.3f}  bias={r['bias']:+.1f}%  "
              f"MAPE={r['MAPE']:.1f}%  R2={r['R2']:.3f}")


if __name__ == "__main__":
    set_style_flag = True
    ps.set_style()
    main()
