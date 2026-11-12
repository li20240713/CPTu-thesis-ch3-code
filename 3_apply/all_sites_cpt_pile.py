"""
3_apply/all_sites_cpt_pile.py
全数据集汇总：七个场地桩端 qp 预测的 1:1 对比与分场地偏差统计。

口径
----
- **不在本脚本重算方法**：逐场地复用各单场地脚本的加载函数与曲线函数
  （`load_*` / `curves_all` / `method_curves`），保证汇总数值与各单场地图
  逐点一致；本脚本只做「取点 → 配对 → 汇总」。
- 本文方法取各场地脚本的六方法曲线（Boussinesq 权重 + 小孔扩张理论窗口，
  见 methods/prop_window.py），与各单场地图口径严格一致。
- 六方法折减系数：Koppejan 0.70 / LCPC 1−0.5·log10(D/36 mm) /
  de Boorder 0.74 / De Beer 不乘 α / T&L2025 0.70 /
  本文：黏土 α(D) = 1−0.5·log10(D/36mm)（ICP-05/LCPC，2026-11-10 定），
  砂土 0.70（NEN 9997-1）；由 methods/prop_kernel.alpha_for 统一给出。
- **Zhang2020 土性更正（2026-11-12）**：原始文献为山东东营粉土/粉质黏土互层
  （Zhang et al. 2020，吉林大学学报(地球科学版) 50(6)），自砂土组移出、
  改按黏土口径（clay_zhang2020_cpt_pile.py），并逐桩（P1/P2/P3）统计；
  土性分组统计与 (h)(i) 面板随之更新，但版面仍在行 2 首格（行内混排）。

图
--
    Fig_all_sites_cpt_pile.svg（13×10.9，3×3，行内混排）
      行 1（黏土）(a) Lehane1994 (b) Kou2018 (c) Lehane2003
      行 2（粉土/砂土）(d) Zhang2020[黏土口径] (e) Amaliahaven (f) Bittar2022
        每格为该场地五种方法的平均相对偏差竖向柱状图
      行 3（汇总）
        (g) 砂土：本文方法 1:1 双对数散点（1:1 线 + ±25% 带 + 统计框）
        (h) 黏土（含 Zhang2020 粉土）：同上
        (i) 五方法分土性偏差柱状（砂土 / 黏土 两组并排）

    注：**T&L2025 不进入本图**（土性未知，不参与场地验证，另行在检验小结中讨论），
    故图中方法为「本文 + 四种文献方法」共 5 种；指标 CSV 仍保留 7 场地 × 6 方法全量。

数据
----
    all_sites_metrics.csv   场地 × 方法的 n / bias% / MAPE% / R²
    all_sites_points.csv    逐点配对（site, soil, pile, obs, 六方法预测）；
                            pile 列：Amaliahaven = P02/P09/P10，
                            Zhang2020 = P1/P2/P3，其余场地为空
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import paths
from methods import plot_style as ps
from methods import prop_window as W
from methods import koppejan as K, lcpc as L
from methods import de_border as B, de_beer as DB
from methods.utils import predict_qp as scan_cone

AP = os.path.join(ROOT, "3_apply")
OUT_FIG = paths.output("05_工程应用", "Fig_all_sites_cpt_pile.svg")
OUT_CSV = paths.generated("validation", "all_sites_metrics.csv")
OUT_PTS = paths.generated("validation", "all_sites_points.csv")

ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70

FIG_SIZE = (13.0, 10.9)
LOG_LIM = (0.1, 100.0)
LOG_TICKS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
# 纵轴：刻度首末正好压在上下框线上，不留空白；上侧仅留 0.2 给柱顶描边。
# 2026-11-10 上午曾因 Kou2018 本文偏差 +70.1% 把上界抬至 80.2；
# 下午黏土改用 α_LCPC(D) 后 Kou 降至 +15.9%，全场最大正偏差 +46.0%（de_border Kou），
# 故上界恢复 60.2。下界 −60、主刻度 20、次刻度 10 与贴边规则均不变。
BIAS_LIM = (-60.0, 60.2)
BIAS_TICKS = list(range(-60, 81, 20))       # 主刻度：8 个标签，首末贴框
BIAS_MINOR = list(range(-60, 81, 10))       # 次刻度：10% 短刻度，不标数字
GRP_LIM = (-60.0, 60.2)
GRP_TICKS = list(range(-60, 61, 20))
GRP_MINOR = list(range(-60, 61, 10))

# 柱状图纵轴标签：中文用宋体，bias 与 % 用 mathtext（与全文公式字体一致）
YLAB_BIAS = r"平均偏差 $\mathrm{bias}\ (\mathrm{\%})$"

FONT_CN = FontProperties(family="SimSun", size=10.0, math_fontfamily="stix")
FONT_LEG = FontProperties(family="SimSun", size=9.5, math_fontfamily="stix")
FONT_TITLE = FontProperties(family="Times New Roman", size=10.5,
                            math_fontfamily="stix")
FONT_EN_SMALL = FontProperties(family="Times New Roman", size=8.6,
                               math_fontfamily="stix")
FONT_CN_SMALL = FontProperties(family="SimSun", size=8.6,
                               math_fontfamily="stix")

# 六方法配色：沿用 clay_lehane2003_cpt_pile.py 的深海军蓝冷色系
METHODS = [
    ("proposed",  "本文方法",                    "#163A5F"),
    ("koppejan",  r"$\mathrm{Koppejan}$",        "#3977A8"),
    ("lcpc",      r"$\mathrm{LCPC}$",            "#159A9C"),
    ("de_border", r"$\mathrm{de\,Boorder}$",     "#8174B5"),
    ("de_beer",   r"$\mathrm{De\,Beer}$",        "#7295B5"),
    ("tl2025",    r"$\mathrm{T&L2025}$",         "#526D82"),
]
KEYS = [m[0] for m in METHODS]                 # 取点/出表用全 6 方法
STYLE = {m[0]: (m[1], m[2]) for m in METHODS}

# 本图只用 5 种方法（T&L2025 土性未知，不参与场地验证）
METHODS_FIG = [m for m in METHODS if m[0] != "tl2025"]
SHORT = {"proposed": "本文", "koppejan": "Koppejan", "lcpc": "LCPC",
         "de_border": "de Boorder", "de_beer": "De Beer"}

# 图面分土性（砂土/黏土）与分组配色
C_SAND = "#7FA0BE"
C_CLAY = "#163A5F"

# 场地顺序（版面行 2 混排：Zhang2020 为粉土，按黏土口径，见 site_zhang2020）
SITE_ORDER = ["Zhang2020", "Amaliahaven", "Bittar2022",
              "Lehane1994", "Kou2018", "Lehane2003", "T&L2025"]
SITE_NAME = {
    "Zhang2020":   "Zhang 2020（粉土）",
    "Amaliahaven": "Amaliahaven",
    "Bittar2022":  "Bittar 2022",
    "Lehane1994":  "Lehane 1994",
    "Kou2018":     "Kou 2018",
    "Lehane2003":  "Lehane 2003",
    "T&L2025":     "T&L 2025",
}
SITE_SOIL = {"Zhang2020": "clay", "Amaliahaven": "sand", "Bittar2022": "sand",
             "Lehane1994": "clay", "Kou2018": "clay", "Lehane2003": "clay",
             "T&L2025": "other"}


def alpha_icp(D):
    """ICP-05 桩端折减系数。"""
    return 1.0 - 0.5 * np.log10(D / 0.036)


def _mod(alias, fname):
    """按路径加载 3_apply 下的单场地脚本（不作为包导入）。"""
    spec = importlib.util.spec_from_file_location(
        alias, os.path.join(AP, fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------ 逐场地取点
def site_zhang2020():
    """Zhang (2020) 东营粉土场地：黏土口径（Mo&Yu 窗口 + α_LCPC(D)）逐桩取点。

    三组贯入记录 P1/P2/P3 共用同一条 qc 剖面（数据未给各桩位 CPT），
    故本文/文献方法的预测在三组间相同，实测侧不同；pile 列记入 pts CSV。
    """
    m = _mod("_s_zhang2020", "clay_zhang2020_cpt_pile.py")
    zq, qc, piles = m.load_piles()
    D = m.D
    zr = (min(z.min() for z, _ in piles.values()),
          max(z.max() for z, _ in piles.values()))
    zs, qp = W.proposed_curves(zq, qc, D, "clay", W.sigma_v_default,
                               step=m.STEP)

    obs_all, pile_all, pred = [], [], {k: [] for k in KEYS}
    zz_k, qa_k = K.koppejan_profile(zq, qc, D, z_range=zr)
    zz_l, qa_l = L.lcpc_profile(zq, qc, D, z_range=zr)
    zz_b, qa_b = B.de_border_profile(zq, qc, D, z_range=zr)
    zz_db, qb_db = DB.de_beer_profile(zq, qc, D, z_range=zr)
    zz_t, qa_t = scan_cone(qc, zq, D, "tl2018", z_range=zr)
    for tag in ("P1", "P2", "P3"):
        zm, qm = piles[tag]
        obs_all.append(qm)
        pile_all.extend([tag] * len(zm))
        pred["proposed"].append(np.interp(zm, zs, qp,
                                          left=np.nan, right=np.nan))
        pred["koppejan"].append(ALPHA_KOPPEJAN * np.interp(zm, zz_k, qa_k))
        pred["lcpc"].append(alpha_icp(D) * np.interp(zm, zz_l, qa_l))
        pred["de_border"].append(ALPHA_DEBORDER * np.interp(zm, zz_b, qa_b))
        pred["de_beer"].append(np.interp(zm, zz_db, qb_db))
        pred["tl2025"].append(ALPHA_TL2025 * np.interp(zm, zz_t, qa_t))
    return dict(site="Zhang2020", obs=np.concatenate(obs_all),
                pred={k: np.concatenate(v) for k, v in pred.items()},
                piles=pile_all)


def site_amaliahaven():
    """Amaliahaven 砂土三桩：桩端单点（实测由光纤轴力折算）。"""
    m = _mod("_s_amaliahaven", "sand_amaliahaven_cpt_pile.py")
    recs = m.load_amaliahaven()
    obs = np.array([r["measured"] for r in recs], float)
    pred = {k: np.array([r["preds"][k] for r in recs], float) for k in KEYS}
    return dict(site="Amaliahaven", obs=obs, pred=pred,
                piles=[r["pile"] for r in recs])


def _site_curve_module(alias, fname, site, loader):
    """Bittar2022 / Kou2018 / Lehane2003 共用：curves_all 六方法 + 逐点配对。"""
    m = _mod(alias, fname)
    _, _, zg, qg, obs = getattr(m, loader)()
    sv = m.sigma_v_eff(zg)
    curves = m.curves_all(zg, qg, sv)[0]   # 各脚本返回 (curves, f_chi[, phi_info])
    oz = np.concatenate([o[0] for o in obs])
    oq = np.concatenate([o[1] for o in obs])
    pred = {k: np.interp(oz, curves[k][0], curves[k][1],
                         left=np.nan, right=np.nan) for k in KEYS}
    return dict(site=site, obs=oq, pred=pred)


def site_lehane1994():
    """Lehane (1994) 黏土：qc 0.005 m 网格 + 实测 qb 剖面。"""
    m = _mod("_s_lehane1994", "clay_lehane1994_cpt_pile.py")
    z, qc, zm, qm = m.load_lehane()
    zr = (float(zm.min()), float(zm.max()))
    curves = m.method_curves(z, qc, m.D_LEHANE, zr)
    pred = {k: np.interp(zm, zz, qp) for k, zz, qp in curves}
    return dict(site="Lehane1994", obs=np.asarray(qm, float), pred=pred)


def site_tl2025():
    """T&L2025 无土性记录：65 / 100 mm 双桩径合并（演示用，不作定量依据）。"""
    m = _mod("_s_tl2025", "other_tl2025_cpt_pile.py")
    cases = m.load_tl2025()
    obs_all, pred_all = [], {k: [] for k in KEYS}
    for _tag, z, qc, zm, qm, D in cases:
        curves = m.method_curves(z, qc, D)
        msk = (zm >= m.Z_RANGE[0]) & (zm <= m.Z_RANGE[1])   # 与单场地图同口径
        obs_all.append(np.asarray(qm[msk], float))
        for k, zz, qp in curves:
            pred_all[k].append(np.interp(zm[msk], zz, qp))
    return dict(site="T&L2025",
                obs=np.concatenate(obs_all),
                pred={k: np.concatenate(v) for k, v in pred_all.items()})


def collect():
    recs = [
        site_zhang2020(),
        site_amaliahaven(),
        _site_curve_module("_s_bittar2022", "sand_bittar2022_cpt_pile.py",
                           "Bittar2022", "load_bittar2022"),
        site_lehane1994(),
        _site_curve_module("_s_kou2018", "clay_kou2018_cpt_pile.py", "Kou2018",
                           "load_kou2018"),
        _site_curve_module("_s_lehane2003", "clay_lehane2003_cpt_pile.py",
                           "Lehane2003", "load_lehane2003"),
        site_tl2025(),
    ]
    return recs


# ------------------------------------------------------------ 统计
def stats(obs, pred):
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    m = np.isfinite(obs) & np.isfinite(pred) & (obs > 0)
    if m.sum() < 2:
        return dict(n=int(m.sum()), bias=np.nan, mape=np.nan, r2=np.nan)
    e = pred[m] - obs[m]
    ss = float(np.sum((obs[m] - obs[m].mean()) ** 2))
    return dict(n=int(m.sum()),
                bias=float(np.mean(e / obs[m]) * 100.0),
                mape=float(np.mean(np.abs(e / obs[m])) * 100.0),
                r2=float(1.0 - np.sum(e ** 2) / ss) if ss > 0 else np.nan)


# ------------------------------------------------------------ 图
def _method_ticks(ax):
    """方法名刻度：文字型标签走新罗马，「本文」走宋体（否则缺字变方块）。"""
    x = np.arange(len(METHODS_FIG))
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m[0]] for m in METHODS_FIG], fontsize=8.0)
    for lbl in ax.get_xticklabels():
        if lbl.get_text() == "本文":
            lbl.set_fontname(ps.FONT_CN)


def _bias_panel(ax, site, tab, letter, ylabel=None):
    """单场地：五种方法的平均相对偏差竖向柱状图（共用 ±70% 纵轴）。"""
    vals = []
    for key, *_ in METHODS_FIG:
        row = tab[(tab["site"] == site) & (tab["method"] == key)]
        vals.append(float(row["bias"].iloc[0]) if len(row) else np.nan)
    x = np.arange(len(METHODS_FIG))
    ax.bar(x, vals, width=0.66, color=[m[2] for m in METHODS_FIG],
           edgecolor="black", linewidth=1.5, zorder=3)
    ax.axhline(0.0, color="0.25", lw=0.9, zorder=4)
    ax.set_xlim(-0.62, len(x) - 0.38)
    ax.set_ylim(*BIAS_LIM)
    ax.set_yticks(BIAS_TICKS)
    ax.set_yticks(BIAS_MINOR, minor=True)
    _method_ticks(ax)
    ax.tick_params(axis="both", labelsize=8.8, pad=3, direction="out",
                   width=1.0, length=4)
    ax.tick_params(axis="y", which="minor", length=2.4, width=0.8,
                   direction="out")
    for sp in ax.spines.values():
        sp.set_linewidth(1.0)
    # 标题含中文（如「Zhang 2020（粉土）」）必须走宋体，否则缺字变空白框
    name = SITE_NAME[site]
    title_font = FONT_CN if any(ord(ch) > 127 for ch in name) else FONT_TITLE
    ax.set_title(f"{letter}  {name}", loc="left",
                 fontproperties=title_font, pad=5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, fontname=ps.FONT_CN, labelpad=4)


def _scatter_panel(ax, obs, pred, letter, title, color):
    """本文方法的预测—实测 1:1 双对数散点（含 ±25% 带与统计框）。"""
    ref = np.logspace(np.log10(LOG_LIM[0]), np.log10(LOG_LIM[1]), 200)
    ax.fill_between(ref, ref * 0.75, ref * 1.25, color="0.5", alpha=0.13,
                    lw=0, zorder=1)
    ax.plot(ref, ref, "-", color="black", lw=1.0, label=r"$\mathrm{1:1}$",
            zorder=2)
    ax.plot(ref, ref * 1.25, "--", color="0.45", lw=0.8,
            label=r"$\mathrm{\pm25\%}$", zorder=2)
    ax.plot(ref, ref * 0.75, "--", color="0.45", lw=0.8, zorder=2)
    ok = (np.isfinite(obs) & np.isfinite(pred) & (obs > 0))
    ax.plot(obs[ok], pred[ok], "o", ms=3.2, mfc="none", mec=color, mew=0.9,
            zorder=4)
    s = stats(obs, pred)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*LOG_LIM)
    ax.set_ylim(*LOG_LIM)
    ax.set_xticks(LOG_TICKS)
    ax.set_yticks(LOG_TICKS)
    ax.set_xticklabels([f"{t:g}" for t in LOG_TICKS], fontsize=8.8)
    ax.set_yticklabels([f"{t:g}" for t in LOG_TICKS], fontsize=8.8)
    ax.set_xlabel(r"实测 $q_p$ ($\mathrm{MPa}$)", fontsize=9.5,
                  fontname=ps.FONT_CN, labelpad=5)
    ax.set_ylabel(r"预测 $q_p$ ($\mathrm{MPa}$)", fontsize=9.5,
                  fontname=ps.FONT_CN, labelpad=5)
    ax.tick_params(axis="both", labelsize=8.8, pad=3, direction="out",
                   width=1.0, length=4)
    for sp in ax.spines.values():
        sp.set_linewidth(1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{letter}  {title}", loc="left", fontproperties=FONT_CN,
                 pad=5)

    lines = [rf"$\mathrm{{bias}}={s['bias']:+.1f}\%$",
             rf"$\mathrm{{MAPE}}={s['mape']:.1f}\%$",
             rf"$R^{{2}}={s['r2']:+.2f}$"]
    ax.text(0.04, 0.96, "\n".join(lines), transform=ax.transAxes,
            fontproperties=FONT_CN, fontsize=8.6, va="top", ha="left",
            linespacing=1.55, zorder=6,
            bbox=dict(boxstyle="round,pad=0.36", fc="white", ec="black",
                      lw=0.9, alpha=1.0))
    leg = ax.legend(loc="lower right", prop=FONT_EN_SMALL, frameon=True,
                    edgecolor="black", facecolor="white", framealpha=1.0,
                    handlelength=1.6, labelspacing=0.3, borderpad=0.4)
    leg.get_frame().set_linewidth(1.2)


def _group_panel(ax, sand_vals, clay_vals, letter):
    """五种方法在砂土/黏土两组上的平均偏差并排柱状。"""
    x = np.arange(len(METHODS_FIG))
    w = 0.36
    ax.bar(x - w / 2, sand_vals, w, color=C_SAND, edgecolor="black",
           linewidth=1.5, label="砂土", zorder=3)
    ax.bar(x + w / 2, clay_vals, w, color=C_CLAY, edgecolor="black",
           linewidth=1.5, label="黏土", zorder=3)
    ax.axhline(0.0, color="0.25", lw=0.9, zorder=4)
    ax.set_xlim(-0.62, len(x) - 0.38)
    ax.set_ylim(*GRP_LIM)
    ax.set_yticks(GRP_TICKS)
    ax.set_yticks(GRP_MINOR, minor=True)
    _method_ticks(ax)
    ax.tick_params(axis="both", labelsize=8.8, pad=3, direction="out",
                   width=1.0, length=4)
    ax.tick_params(axis="y", which="minor", length=2.4, width=0.8,
                   direction="out")
    for sp in ax.spines.values():
        sp.set_linewidth(1.0)
    ax.set_ylabel(YLAB_BIAS, fontsize=9.5, fontname=ps.FONT_CN, labelpad=4)
    ax.set_title(f"{letter}  分土性偏差汇总", loc="left",
                 fontproperties=FONT_CN, pad=5)
    leg = ax.legend(loc="upper right", prop=FONT_CN_SMALL, frameon=True,
                    edgecolor="black", facecolor="white", framealpha=1.0,
                    handlelength=1.2, labelspacing=0.3, borderpad=0.4)
    leg.get_frame().set_linewidth(1.2)


def _pooled(pts, soil, key="proposed"):
    """按土性合并逐点（多场地拼接），返回 (obs, pred)。"""
    sub = pts[pts["soil"] == soil]
    return sub["obs_qp"].values, sub["pred_" + key].values


def plot_summary(tab, pts):
    fig = plt.figure(figsize=FIG_SIZE)
    gs = fig.add_gridspec(3, 3, height_ratios=[2.55, 2.55, 3.10],
                          hspace=0.34, wspace=0.30,
                          left=0.062, right=0.985, top=0.962, bottom=0.058)
    axs = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(3)]

    # ---------------- 行 1 / 行 2：逐场地竖向柱状 ----------------
    # 行 2 首格 Zhang2020 为东营粉土场地，按黏土口径（Mo&Yu 窗口 + α_LCPC(D)），
    # 2026-11-12 自砂土组移出；行标签相应改为「粉土 / 砂土场地」。
    rows = [("clay", ["Lehane1994", "Kou2018", "Lehane2003"], "黏土场地"),
            ("sand", ["Zhang2020", "Amaliahaven", "Bittar2022"],
             "粉土 / 砂土场地")]
    letters = "abcdefghi"
    for r, (_soil, sites, _lab) in enumerate(rows):
        for c, site in enumerate(sites):
            _bias_panel(axs[r][c], site, tab, f"({letters[r * 3 + c]})",
                        ylabel=(YLAB_BIAS if c == 0 else None))

    # 行标签（竖排，放在左侧留白内）
    for r, (_soil, _sites, lab) in enumerate(rows):
        pos = axs[r][0].get_position()
        fig.text(0.013, 0.5 * (pos.y0 + pos.y1), lab, rotation=90,
                 va="center", ha="center", fontproperties=FONT_CN)

    # ---------------- 行 3：本文 1:1（砂 / 黏）+ 分土性偏差 ----------------
    for c, (soil, title) in enumerate([("sand", "砂土场地"),
                                       ("clay", "黏土场地（含 Zhang 粉土）")]):
        obs, pred = _pooled(pts, soil)
        _scatter_panel(axs[2][c], obs, pred, f"({letters[6 + c]})", title,
                       C_CLAY)

    sand_b, clay_b = [], []
    for key, *_ in METHODS_FIG:
        sand_b.append(stats(*_pooled(pts, "sand", key))["bias"])
        clay_b.append(stats(*_pooled(pts, "clay", key))["bias"])
    _group_panel(axs[2][2], sand_b, clay_b, "(i)")

    ps.save(fig, OUT_FIG, bbox=None)
    print("已保存", OUT_FIG)
    print("  分土性 bias（%）：砂土", [round(v, 1) for v in sand_b])
    print("                   黏土", [round(v, 1) for v in clay_b])
    return fig


def main():
    ps.set_style()
    os.makedirs(paths.output("05_工程应用"), exist_ok=True)
    recs = collect()

    tab = []
    print("== 逐场地样本数 ==")
    for r in recs:
        n = stats(r["obs"], r["pred"]["proposed"])["n"]
        print(f"  {r['site']:<14s} {SITE_SOIL[r['site']]:<5s} n={n}")
        for key, lab, _col in METHODS:
            s = stats(r["obs"], r["pred"][key])
            tab.append(dict(site=r["site"], soil=SITE_SOIL[r["site"]],
                            method=key, n=s["n"], bias=s["bias"],
                            mape=s["mape"], r2=s["r2"]))
    tab = pd.DataFrame(tab)
    tab.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("已保存", OUT_CSV)

    pts = []
    for r in recs:
        piles = r.get("piles") or [""] * len(np.asarray(r["obs"], float))
        for i, o in enumerate(np.asarray(r["obs"], float)):
            row = dict(site=r["site"], soil=SITE_SOIL[r["site"]],
                       pile=piles[i], obs_qp=o)
            for key, *_ in METHODS:
                row["pred_" + key] = float(np.asarray(r["pred"][key])[i])
            pts.append(row)
    pts = pd.DataFrame(pts)
    pts.to_csv(OUT_PTS, index=False, encoding="utf-8-sig")
    print("已保存", OUT_PTS)

    print("== 分场地偏差（%）==")
    pv = tab.pivot(index="site", columns="method", values="bias")
    print(pv.reindex(SITE_ORDER)[KEYS].round(1).to_string())

    fig = plot_summary(tab, pts)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "all_sites_cpt_pile.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)


if __name__ == "__main__":
    main()
