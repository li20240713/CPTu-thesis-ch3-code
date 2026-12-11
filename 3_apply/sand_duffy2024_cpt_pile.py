"""
3_apply/sand_duffy2024_cpt_pile.py — Duffy et al. (2024) 极密实砂场地三桩预测与指标。

2026-11-20 起本脚本不再产出正式图件：原全深度剖面图与两桩误差图
（Fig_sand_duffy2024_cpt_pile_profiles / error）已从正文撤除，逐场地六方法
bias/MAPE 并入 Fig_all_sites_method_metrics（图 3-15）。绘图函数保留供本地诊断，
main() 不再调用；仍需本脚本产出 Duffy2024_metrics.csv（all_sites_export 取点入口）。

数据来源
--------
    Duffy K.J., Gavin K.G., Korff M., de Lange D.A., Roubos A.A. (2024).
    Influence of the installation method on the axial capacity of piles in very dense sand.
    JGGE 150(6): 04024043；数据 4TU.ResearchData（CC BY 4.0）。
    场地位于荷兰鹿特丹港 Amaliahaven；数据目录沿用 `0_Data/amaliahaven/`（随数据走，不改名）。
    三根打入预制混凝土方桩（pile_type = driven_precast）P02/P09/P10 的桩位 CPT + 光纤（FBG）荷载传递实测。
    实测 qp = 最大加载级末段（最后 35% 时段）最深光纤测点轴力均值 / 桩端面积。
    每桩仅一个实测/预测点（桩端单点，无连续曲线）。

坐标基准
--------
    图件统一用**地表以下深度 z（m，向下为正）**；原始 GEF / 载荷表用 NAP 标高 z_nap，
    换算 z = z_nap_surface − z_nap（地表 +3.91 / +3.94 / +3.95 m NAP）。
    桩端 31.65 / 31.23 / 31.75 m（地表下）= −27.74 / −27.29 / −27.80 m NAP。
    桩位 CPT 深至 44.57 / 44.45 / 33.15 m（P02 / P09 / P10）。

口径
----
    本文方法：Boussinesq 权重（a = D/2）+ 小孔扩张理论窗口，qp = α·q_c,avg；
    砂土 α = 0.70（NEN 9997-1），黏土自 2026-11-10 起改取 α_LCPC(D)。
    六方法：Koppejan / LCPC / de Boorder / De Beer / T&L2025 / 本文。
    绘图曲线（2026-11-12 用户决定）：沿**整条 CPT 深度**扫描，浅部与端部窗口
    覆盖率不足的点由 MIN_COV = 0.80 置 nan、曲线自然中断；不降低覆盖率门槛。
    桩端单点 preds 仍用桩端 ±2 m 局部曲线插值，保证误差图与汇总指标口径不变。
    误差图口径（2026-11-12 用户决定）：**只取 P02 / P09 两桩**，P10 的预测数据
    （六方法全部）不进误差图——该桩位 CPT 末端 33.15 m 短于本文窗口下界 33.77 m，
    覆盖率 0.794 < MIN_COV = 0.80，若保留会使本文 n=2、其余方法 n=3 而不同基准。
    剖面图 (c) 面板、逐桩 CSV 与 all_sites 汇总仍保留 P10 原始记录备查。

面板
----
    图 1（1×3，8.0×10.0 竖长方形）：(a)(b)(c) 三桩，六方法沿全深度 qp 预测曲线
        + 实测桩端值（红色空心星 + 桩端横虚线 + 右上角数值，仅面板内标注）
        坐标：x 0–60 MPa / 步长 10；y 地表下深度 0–45 m / 步长 5（0 在上、45 在下）
        三面板共享深度轴（仅最左显示刻度）
        整张图共享一个图例（图底一行 7 项，含实测点）
    图 2（1×1，8.0×7.0）：误差分析 1:1 散点（x=预测 qp，y=实测 qp），六方法×两桩
        （P02 / P09；P10 全方法排除，图内标注理由）
        坐标：x、y 均 0–40 MPa / 步长 10，等比例（1:1 线呈 45°）
        右下角 inset：六方法 RMSE 柱状图（线性轴 + 柱顶标数值，统一 n=2）

输出
----
    数据 0_Data/generated/validation/Duffy2024_metrics.csv
    （原两张图 2026-11-20 撤除，绘图函数仅留作本地诊断，main() 不再调用）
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
from methods.m00_format.utils import predict_qp as scan_cone

paths.add_data_path()
from amaliahaven_data import (find_cpt, gauge_levels, load_datums,
                              load_load_distrib, load_pile_details,
                              load_topside)  # 数据加载层随 0_Data/ 目录保留原名

OUT_FIG1 = paths.output("05_engineering_application", "Fig_sand_duffy2024_cpt_pile_profiles.svg")
OUT_FIG2 = paths.output("05_engineering_application", "Fig_sand_duffy2024_cpt_pile_error.svg")
OUT_CSV = paths.generated("validation", "Duffy2024_metrics.csv")

# 本文 α 由 W.proposed_* 按土性自动取（砂土 0.70、黏土 α_LCPC(D)），
# 见 methods/prop_kernel.alpha_for；下方常量仅用于五文献方法。
ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
PILE_AA = ("P02", "P09", "P10")
# 误差图（图 2）专用口径：P10 桩位 CPT 只到 33.15 m，桩端 31.75 m 处本文
# 窗口下界需 33.77 m（cov 0.794 < 0.80）。为使六方法样本量一致，P10 的
# 六方法预测全部不进误差图；剖面图与 CSV 仍按 PILE_AA 三桩输出。
ERROR_PILES = ("P02", "P09")
TAIL_FRAC = 0.35
TIP_WINDOW_HALF = 2.0      # 桩端单点 preds 的局部扫描半宽（保持既有指标口径）
STEP = 0.02
# ---- 绘图曲线：沿整条 CPT 深度扫描，z_range 由每桩剖面动态给出 ----
# ---- 坐标轴固定范围（三桩统一，便于横向对比）----
X_LIM = (0.0, 60.0)        # 图 1 x：qp 0–60 MPa，步长 10
X_STEP = 10.0
Y_LIM = (0.0, 45.0)        # 图 1 y：地表下深度 0–45 m，步长 5（0 在上、45 在下）
Y_STEP = 5.0
ERR_LIM = (0.0, 40.0)      # 图 2 两轴：0–40 MPa，步长 10
ERR_STEP = 10.0
FONT_CN = FontProperties(family="SimSun", size=12, math_fontfamily="stix")
# 图底一行 7 项共享图例（字号压到 9.5 才能在一行内放下）
FONT_LEG = FontProperties(family="SimSun", size=9.5, math_fontfamily="stix")
# inset 柱状图小字号（FontProperties 必须在创建时锁定 math_fontfamily="stix"）
FONT_TICK = FontProperties(family="SimSun", size=9.0, math_fontfamily="stix")
FONT_NUM = FontProperties(family="Times New Roman", size=8.0,
                          math_fontfamily="stix")
# inset 内「有效桩数」注记（含中文，必须显式 SimSun）
FONT_NOTE = FontProperties(family="SimSun", size=8.0, math_fontfamily="stix")
PILE_COLORS = {"P02": "#1C4D8D", "P09": "#088395", "P10": "#C0504D"}

# 六方法样式：key, 图例, 颜色, 线型, 线宽, 散点 marker（2026-11-02 冷色调科研配色）
METHODS = [
    ("koppejan",  r"$\mathrm{Koppejan}$",    "#2693A5", "--",  1.0, "s"),
    ("lcpc",      r"$\mathrm{LCPC}$",        "#56A6C8", "-.",  1.0, "^"),
    ("de_border", r"$\mathrm{de\,Boorder}$", "#756BB1", "--",  1.0, "D"),
    ("de_beer",   r"$\mathrm{De\,Beer}$",    "#8296AA", ":",   1.0, "v"),
    ("tl2025",    r"$\mathrm{T&L2025}$",    "#168C83", "-.",  1.2, "*"),
    ("proposed",  "本文方法",                 "#174A7E", "-",   2.0, "o"),
]
STYLE = {m[0]: m[1:] for m in METHODS}
OBS_LABEL = r"实测 $q_p$"          # 实测点（空心星，红）
# 共享图例一行排列顺序（末尾追加实测点）：
#   Koppejan  LCPC  de Boorder  De Beer  T&L2025  本文方法  实测 q_p
LEGEND_ORDER = ["koppejan", "lcpc", "de_border", "de_beer", "tl2025",
                "proposed"]
# inset 柱状图横轴简写（mathtext 内 \& 非法，用裸 &）
SHORT_NAME = {
    "koppejan":  r"$\mathrm{Koppejan}$",
    "lcpc":      r"$\mathrm{LCPC}$",
    "de_border": r"$\mathrm{de\,Boorder}$",
    "de_beer":   r"$\mathrm{De\,Beer}$",
    "tl2025":    r"$\mathrm{T&L2025}$",
    "proposed":  r"本文",
}


def method_curves(z, qc, D, z_range, step=STEP):
    """六方法沿深度 qp 预测曲线，统一 qp = α·qc,avg（De Beer 已含折减）。"""
    out = []
    zz, qa = K.koppejan_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("koppejan", zz, ALPHA_KOPPEJAN * qa))
    zz, qa = L.lcpc_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("lcpc", zz, P.alpha_lcpc(D) * qa))
    zz, qa = B.de_border_profile(z, qc, D, z_range=z_range, step=step)
    out.append(("de_border", zz, ALPHA_DEBORDER * qa))
    # De Beer 的 σ′v 用场地应力，Step 2 重度为水位以下 γ′ = 20 − 9.81
    zz, qb = DB.de_beer_profile(z, qc, D, z_range=z_range,
                                sigma_v_eff=W.sigma_v_duffy2024(z),
                                gamma_step2=20.0 - 9.81)
    out.append(("de_beer", zz, qb))
    zz, qa = scan_cone(qc, z, D, "tl2018", z_range=z_range)
    out.append(("tl2025", zz, ALPHA_TL2025 * qa))
    zz, qp = W.proposed_curves(z, qc, D, "sand", W.sigma_v_duffy2024,
                               z_range=z_range, step=step)
    out.append(("proposed", zz, qp))
    return out


def tip_qp_duffy2024(pile, D_eq):
    """实测 qp：最大加载级末段最深光纤测点轴力均值 / 面积（MPa）。"""
    dm = load_datums(pile)
    ld = (load_load_distrib(pile, "fbg").dropna(subset=["timestamp"])
          .set_index("timestamp").sort_index())
    tp = (load_topside(pile).dropna(subset=["timestamp"])
          .set_index("timestamp").sort_index())
    deepest = str(gauge_levels(ld.reset_index())[-1])
    A = 0.25 * np.pi * D_eq ** 2

    best_f, q_best = -np.inf, np.nan
    for _, r in dm.iterrows():
        if not str(r.iloc[0]).startswith("step"):
            continue
        t0, t1 = r.iloc[2], r.iloc[3]
        if pd.isna(t0) or pd.isna(t1):
            continue
        ta = t0 + (t1 - t0) * (1.0 - TAIL_FRAC)
        seg = tp.loc[(tp.index >= ta) & (tp.index <= t1)]
        if seg.empty:
            continue
        F = float(seg["F_total"].mean())
        if F > best_f:
            best_f = F
            seg2 = ld.loc[(ld.index >= ta) & (ld.index <= t1), deepest]
            q_best = (float(seg2.mean()) / A / 1000.0
                      if not seg2.empty else np.nan)
    return q_best


def load_duffy2024():
    """三桩：实测 qp、桩端深度、CPT 剖面、绘图曲线 + 桩端处预测值。

    两套曲线分开算：
      * curves（绘图）：沿整条 CPT 深度扫描，覆盖率不足处由 MIN_COV 置 nan；
      * curves_tip（取值）：桩端 ±2 m 局部扫描，保持既有 preds 插值网格不变，
        使误差图与 all_sites 汇总指标与全深度改图前完全一致。
    """
    det = load_pile_details().set_index("pile")
    recs = []
    for p in PILE_AA:
        r = det.loc[p]
        D = float(r["D_eq"])
        g = find_cpt(p)
        if g is None:
            print(f"{p}: 无桩位 CPT，跳过")
            continue
        fin = np.isfinite(g["depth"]) & np.isfinite(g["qc"])
        z, qc = g["depth"][fin], g["qc"][fin]
        z_tip = g["z_surface"] - float(r["pile_depth"])
        measured = tip_qp_duffy2024(p, D)

        # 绘图曲线：整条 CPT 剖面（P02/P09 约 0–44.5 m，P10 约 0–33.2 m）
        z_full = (float(np.nanmin(z)), float(np.nanmax(z)))
        curves = method_curves(z, qc, D, z_full)
        # 桩端取值曲线：局部 ±2 m，网格相位与改图前一致
        z_tip_range = (z_tip - TIP_WINDOW_HALF, z_tip + TIP_WINDOW_HALF)
        curves_tip = method_curves(z, qc, D, z_tip_range)
        # 桩端处各方法预测值（曲线在 z_tip 处插值）
        preds = {}
        for key, zz, qp in curves_tip:
            preds[key] = float(np.interp(z_tip, zz, qp))
        # 桩端单点预测直接算，避免扫描曲线端点覆盖率不足导致 NaN
        preds["proposed"] = W.proposed_at(
            z, qc, z_tip, D, "sand", W.sigma_v_duffy2024)
        recs.append({
            "pile": p, "D": D, "z_tip": z_tip, "measured": measured,
            "z": z, "qc": qc, "curves": curves, "preds": preds,
        })
    return recs


# ---------------------------------------------------------------- 图 1
def plot_profiles(recs):
    # 诊断：确认全深度曲线的数值范围落在固定 x 轴内（超界时需调整 X_LIM）
    qp_all = [np.asarray(qp, float)[np.isfinite(qp)]
              for r in recs for _, _, qp in r["curves"]]
    qp_all = np.concatenate([a for a in qp_all if a.size])
    if qp_all.size:
        print(f"绘图曲线 qp 范围：{qp_all.min():.1f} – {qp_all.max():.1f} MPa"
              f"（x 轴固定 {X_LIM[0]:.0f}–{X_LIM[1]:.0f} MPa）")
    fig, axs = ps.new_figure(8.0, 10.0, nrows=1, ncols=3)
    # 三面板同一深度轴：只在最左显示深度刻度，其余共享
    axs[1].sharey(axs[0])
    axs[2].sharey(axs[0])
    for ax, r in zip(axs, recs):
        p = r["pile"]
        # 六方法沿深度预测曲线
        for key, zz, qp in r["curves"]:
            label, color, ls, lw, _ = STYLE[key]
            m = np.isfinite(qp)
            ax.plot(qp[m], zz[m], ls=ls, color=color, lw=lw, label=label,
                    zorder=3)
        # 实测桩端值：桩端深度处标一个红空心星 + 横虚线 + 数值（面板内标注，不进图例）
        ax.plot([r["measured"]], [r["z_tip"]], marker="*", ls="none",
                mfc="none", mec="red", mew=1.3, ms=13, zorder=6)
        ax.axhline(r["z_tip"], color="red", lw=0.8, ls="--", alpha=0.5,
                   zorder=2)
        ax.set_xlabel(r"桩端阻力 $q_p$ ($\mathrm{MPa}$)", fontsize=10.5,
                      fontname=ps.FONT_CN, labelpad=7)
        if ax is axs[0]:
            ax.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=11,
                          fontname=ps.FONT_CN, labelpad=7)
        else:
            ax.tick_params(labelleft=False)
        ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
        # ⚠ 坐标限必须放在 apply_base_style 之后：其内部的 invert_yaxis()
        #    会覆盖先前设置的 ylim。set_ylim(45, 0) 在已反转轴上 = 0 在上。
        ax.set_xlim(*X_LIM)
        ax.set_xticks(np.arange(X_LIM[0], X_LIM[1] + 1e-9, X_STEP))
        ax.set_ylim(Y_LIM[1], Y_LIM[0])
        ax.set_yticks(np.arange(Y_LIM[0], Y_LIM[1] + 1e-9, Y_STEP))
        # 实测值标注：与 (a)(b)(c) 标号同一行、左对齐排在标号右侧（窄面板防重叠）
        ax.text(0.33, 0.982,
                rf"实测 $q_p={r['measured']:.1f}$ $\mathrm{{MPa}}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=9,
                color="red", fontproperties=FONT_CN)

    # ---- 整张图共享一个图例（图底一行 7 项，含实测点）----
    h0, l0 = axs[0].get_legend_handles_labels()
    by_label = dict(zip(l0, h0))
    obs_proxy = plt.Line2D([], [], marker="*", ls="none", mfc="none",
                           mec="red", mew=1.3, ms=11)
    handles = [by_label[STYLE[k][0]] for k in LEGEND_ORDER] + [obs_proxy]
    labels = [STYLE[k][0] for k in LEGEND_ORDER] + [OBS_LABEL]
    leg = fig.legend(handles, labels, loc="lower center", ncol=7,
                     bbox_to_anchor=(0.5, 0.004), frameon=True,
                     prop=FONT_LEG, handlelength=1.9, columnspacing=1.5,
                     handletextpad=0.6, borderpad=0.5)
    leg.get_frame().set_linewidth(1.5)
    leg.get_frame().set_edgecolor("black")

    for ax, r, tag in zip(axs, recs, ["(a) P02", "(b) P09", "(c) P10"]):
        ps.label_panel(ax, tag)
    fig.tight_layout(pad=0.9, w_pad=0.9, rect=(0, 0.055, 1, 1))
    ps.save(fig, OUT_FIG1, dpi=300, bbox=None)
    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "sand_duffy2024_cpt_pile_profiles.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    print(f"已保存 {OUT_FIG1}")


def error_records(recs):
    """误差图口径：只保留 P02 / P09，P10 的六方法预测全部排除。

    P10 桩位 CPT 末端 33.15 m < 桩端 31.75 m 处本文窗口下界 33.77 m
    （覆盖率 0.794 < MIN_COV = 0.80），本文预测为 nan。为使六方法在**同一
    样本量**下比较（统一 n = 2），误差图的散点与 RMSE 都不含 P10；
    剖面图、逐桩 CSV 与 all_sites 汇总仍按 PILE_AA 三桩保留。
    """
    return [r for r in recs if r["pile"] in ERROR_PILES]


def rmse_by_method(recs):
    """各方法 RMSE（按有效桩等权），返回 {key: (rmse, n_valid)}。

    调用方（`plot_error` / `main` 的打印）一律传 `error_records(recs)`，
    故正常情况下六方法都是 n = 2。此处仍跳过 nan 并回传有效点数，
    作为防止某方法缺测时柱子整根消失的防御；不改动 MIN_COV，
    也不对外延拓 qc 剖面。
    """
    out = {}
    for k in STYLE:
        err = np.asarray([r["preds"][k] - r["measured"] for r in recs], float)
        ok = np.isfinite(err)
        val = (float(np.sqrt(np.mean(err[ok] ** 2)))
               if ok.any() else float("nan"))
        out[k] = (val, int(ok.sum()))
    return out


# ---------------------------------------------------------------- 图 2
def plot_error(recs):
    recs = error_records(recs)          # P10 全方法排除，统一 n = 2
    fig, ax = ps.new_figure(8.0, 7.0, nrows=1, ncols=1)

    # 六方法 × 两桩散点：x = 预测，y = 实测
    for key, (label, color, _, _, mk) in STYLE.items():
        xs = [r["preds"][key] for r in recs]
        ys = [r["measured"] for r in recs]
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        m = np.isfinite(xs) & np.isfinite(ys)
        ax.plot(xs[m], ys[m], mk, mfc="none", mec=color, mew=1.2, ms=7,
                label=label, ls="none", zorder=4)

    lo, hi = ERR_LIM
    ref = np.linspace(lo, hi, 100)
    ax.fill_between(ref, ref * 0.75, ref * 1.25, color="grey", alpha=0.15,
                    lw=0, zorder=1)
    ax.plot(ref, ref, "-", color="black", lw=1.0, zorder=2,
            label=r"$\mathrm{1:1}$线")
    ax.plot(ref, ref * 1.25, "--", color="grey", lw=0.8, zorder=2,
            label=r"$\mathrm{\pm 25\%}$误差带")
    ax.plot(ref, ref * 0.75, "--", color="grey", lw=0.8, zorder=2)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks(np.arange(lo, hi + 1e-9, ERR_STEP))
    ax.set_yticks(np.arange(lo, hi + 1e-9, ERR_STEP))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"预测 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ax.set_ylabel(r"实测 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    leg = ax.legend(loc="upper left", frameon=True, prop=FONT_CN, fontsize=9)
    leg.get_frame().set_linewidth(1.0)

    # ---- 右下角 inset：六方法 RMSE 柱状图 ----
    # 该区（x 约 22–39、y 约 2–14 MPa）在 ±25% 误差带下方，无散点，为空白区
    rmse = rmse_by_method(recs)
    keys = list(STYLE)
    vals = [rmse[k][0] for k in keys]
    ns = [rmse[k][1] for k in keys]
    vmax = max(v for v in vals if np.isfinite(v))
    n_full = len(recs)
    axin = ax.inset_axes([0.54, 0.085, 0.44, 0.30])
    for i, (k, v, n) in enumerate(zip(keys, vals, ns)):
        # 有效桩不足 n_full 的柱子加斜线，避免被误读为同样本量对比
        axin.bar(i, v, width=0.62, color=STYLE[k][1],
                 edgecolor="black", linewidth=0.6, zorder=3,
                 hatch="//" if n < n_full else None)
    for i, (v, n) in enumerate(zip(vals, ns)):
        axin.text(i, v + vmax * 0.03,
                  f"{v:.2f}" + ("*" if n < n_full else ""), ha="center",
                  va="bottom", fontproperties=FONT_NUM, zorder=4)
    # 统一口径说明：P10 全方法排除后六方法均 n=2，柱子可直接横向比较。
    # 注记放在 inset 上方的主图空白区（误差带下方无散点），避免白底压住
    # LCPC 柱顶数值；若未来某方法仍缺测，斜线 + 柱顶 * 会自动给出提示。
    ax.text(0.98, 0.405, "n = 2（P10 全方法排除：CPT 深度不足）",
            transform=ax.transAxes, ha="right", va="bottom",
            fontproperties=FONT_NOTE, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none",
                      alpha=0.85, pad=1.5))
    axin.set_xticks(np.arange(len(keys)))
    axin.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right", fontproperties=FONT_TICK)
    axin.set_ylim(0, vmax * 1.30)
    axin.set_ylabel(r"$\mathrm{RMSE\ (MPa)}$", fontsize=9.5)
    axin.tick_params(axis="both", labelsize=8.5)
    axin.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=0)
    for sp in axin.spines.values():
        sp.set_linewidth(0.8)
    fig.tight_layout()
    ps.save(fig, OUT_FIG2, dpi=300, bbox=None)
    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "sand_duffy2024_cpt_pile_error.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    print(f"已保存 {OUT_FIG2}")


def main():
    recs = load_duffy2024()
    # 2026-11-20：两张正式图已撤除（结果并入 Fig_all_sites_method_metrics），
    # 不再调用 plot_profiles / plot_error；两函数仅保留供本地诊断按需手工调用。
    rows = []
    for r in recs:
        for key, (label, *_rest) in STYLE.items():
            pr = r["preds"][key]
            rows.append(dict(pile=r["pile"], method=key, D=r["D"],
                             z_tip=r["z_tip"], measured=r["measured"],
                             predicted=pr,
                             ratio=pr / r["measured"] if pr == pr else np.nan))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")
    print("\n  六方法 RMSE（误差图口径：P02/P09，P10 全方法排除，MPa）：")
    for k, (v, n) in sorted(rmse_by_method(error_records(recs)).items(),
                            key=lambda kv: kv[1][0]):
        print(f"    {k:<10s} {v:5.2f}  (n={n})")
    print("\n  以下逐桩明细与 CSV 仍含 P10（备查，误差图已排除）：")
    for r in recs:
        print(f"\n  {r['pile']}  实测={r['measured']:.1f} MPa  (z_tip={r['z_tip']:.2f} m)")
        for key, (label, *_rest) in STYLE.items():
            pr = r["preds"][key]
            off = (pr / r["measured"] - 1.0) * 100.0
            print(f"    {key:<10s} 预测={pr:5.1f}  偏差={off:+5.1f}%")


if __name__ == "__main__":
    ps.set_style()
    main()
