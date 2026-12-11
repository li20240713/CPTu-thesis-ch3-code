"""
3_apply/site_metrics_summary.py — 全部场地验证指标汇总：按土性分组 2×2 + 六方法场地九宫格。

数据来源
--------
    0_Data/generated/validation/all_sites_points.csv   7 个主场地逐点逐方法预测（540 点）
                                                      （生成器：3_apply/all_sites_export.py，
                                                      2026-11-18 由原 all_sites_cpt_pile.py
                                                      拆分——该脚本只留 CSV 导出，老图已废）
    0_Data/generated/validation/Niazi2014_metrics.csv  Niazi2014 黏土组逐桩逐方法（B1 口径，16 桩）
    0_Data/generated/validation/ICL2015_metrics.csv    ICL 砂土数据库逐桩逐方法（n=32）

统计口径（2026-11-16 用户定）
----------------------------
    ① 六方法共同有效样本：每场地内六方法预测与实测均有限的点/桩；
    ② 指标定义（与各场地脚本 stat() 同源）：
       bias = mean[(pred−obs)/obs]·100%；MAPE = mean|(pred−obs)/obs|·100%；
       R² = 1 − Σ(pred−obs)² / Σ(obs−均值)²（分母为该场地实测总波动）；
    ③ RMSE 因量纲 MPa（各库 qc 量级差 10 倍）不进跨场地对比，只出现在各场地分图；
    ④ 场地分组（2026-11-16 定、2026-11-20 土性标签统一）：砂土 Bittar2022 /
      Duffy2024 / ICL2015；黏土 Lehane2003 / Kou2018 / Zhang2020 / Lehane1994 /
      Niazi2014；第三排为**其余场地**行（含数据库条目与演示场地），格内标注具体土类。
      ICL2015 / Niazi2014 为数据库级 C 级证据；T&L2025（砂土，层状）仍作演示
      不进 §3 汇总统计，仅列于九宫格第三排。

图件
----
    图 1  5_Output/05_engineering_application/Fig_soil_group_summary.svg
          2×2 按土性汇总（2026-11-17 用户定，原九宫格矩阵图 Fig_site_metrics_matrix
          已废、备份至 .workbuddy/trash_20261117_matrix/）：
          (a) 砂土组 1:1 误差图，只画本文方法散点（池化 80 点；0–40 MPa / 10）
          (b) 黏土组 1:1 误差图，只画本文方法散点（池化 339 点；0–10 MPa / 2）
          (c) 砂土组六方法 bias / MAPE 双柱（场地等权口径）
          (d) 黏土组六方法 bias / MAPE 双柱（场地等权口径）
          两柱状面板 y 标签统一 $\\mathrm{bias}\\ /\\ \\mathrm{MAPE}\\ (\\%)$，各带图例；
          不标 n（2026-11-17 用户定）。
    图 2  5_Output/05_engineering_application/Fig_all_sites_method_metrics.svg
          3×3 场地九宫格：每格 x = 6 方法，每方法 bias / MAPE 两根柱（红/蓝），
          统一纵轴 −60…+140%、步长 20；本文方法柱组浅灰底纹带、首格图例；
          R² 量纲不同不入本图（2026-11-17 用户定，原三面板版本已废）。

分组口径（图 1，2026-11-17 用户定）
------------------------------------
    砂土 = Bittar2022 + Duffy2024 + ICL2015（T&L2025 为砂土演示场地，不入本组统计）；
    黏土 = Lehane2003 + Kou2018 + Zhang2020 + Lehane1994 + Niazi2014。
    柱状指标用**场地等权**：先在每个场地内算 bias / MAPE，再对组内场地取均值
    （避免 Zhang2020 的 165 点、ICL 的 32 桩这类样本量差异主导组均值）；
    (a)(b) 散点仍为逐点池化，两种口径的差异在正文说明。
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps

OUT_GROUPS = paths.output("05_engineering_application", "Fig_soil_group_summary.svg")
OUT_METHODS = paths.output("05_engineering_application", "Fig_all_sites_method_metrics.svg")

# 六方法：key, 图例（汇总柱状用）, 颜色（主场地脚本深海军蓝冷色系）
METHODS = [
    ("proposed",  "本文方法",                 "#163A5F"),
    ("koppejan",  r"$\mathrm{Koppejan}$",     "#3977A8"),
    ("lcpc",      r"$\mathrm{LCPC}$",         "#159A9C"),
    ("de_border", r"$\mathrm{de\,Boorder}$",  "#8174B5"),
    ("de_beer",   r"$\mathrm{De\,Beer}$",     "#7295B5"),
    ("tl2025",    r"$\mathrm{T&L2025}$",      "#526D82"),
]
PRED_COL = {"proposed": "pred_proposed", "koppejan": "pred_koppejan",
            "lcpc": "pred_lcpc", "de_border": "pred_de_border",
            "de_beer": "pred_de_beer", "tl2025": "pred_tl2025"}

# 场地分组（2026-11-16 用户确认）；label 为汇总柱状 x 轴标签
ROWS = [
    ("砂土", [
        ("Bittar2022", "Bittar2022\n(砂土)"),
        ("Duffy2024", "Duffy2024\n(砂土)"),
        ("ICL2015", "ICL2015\n(砂土·数据库)"),
    ]),
    ("黏土", [
        ("Lehane2003", "Lehane2003\n(黏土)"),
        ("Kou2018", "Kou2018\n(黏土)"),
        ("Zhang2020", "Zhang2020\n(黏土)"),
    ]),
    ("其余场地（数据库/演示）", [
        ("Lehane1994", "Lehane1994\n(黏土)"),
        ("Niazi2014", "Niazi2014\n(黏土·数据库)"),
        ("T&L2025", "T&L2025\n(砂土)"),
    ]),
]
ALL_SITES = [s for _, row in ROWS for s, _ in row]

# 图 1 土性分组：T&L2025 归砂土（演示场地），但不进砂土组统计
GROUPS = [
    ("砂土组", ["Bittar2022", "Duffy2024", "ICL2015"],
     dict(err_lim=(0.0, 40.0), err_step=10.0, ms=10.0, decim=1,
          ylim=(-20.0, 80.0), ystep=20.0)),
    ("黏土组", ["Lehane2003", "Kou2018", "Zhang2020", "Lehane1994", "Niazi2014"],
     dict(err_lim=(0.0, 10.0), err_step=2.0, ms=10.0, decim=4,
          ylim=(-20.0, 70.0), ystep=20.0)),
]

# 指标配色与柱规格（图 1 (c)(d) 与图 2 共用）
C_BIAS, C_MAPE = "#C65B5B", "#56A6C8"      # bias 红 / MAPE 中蓝
C_ERR = "#174A7E"                          # 误差图散点（深蓝）
Y_LIM = (-60.0, 140.0)                     # 图 2 统一纵轴（%），步长 20
Y_STEP = 20.0
BAR_W = 0.30                               # 单柱宽
BAR_OFF = 0.16                             # 双柱相对组中心的偏移
BAR_LW = 1.0                               # 柱边线宽


def metrics_of(obs, pred):
    """一组配对的 bias(%) / MAPE(%) / R²；不足 2 点返回 nan。"""
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    m = np.isfinite(obs) & np.isfinite(pred)
    if m.sum() < 2:
        return np.nan, np.nan, np.nan
    obs, pred = obs[m], pred[m]
    e = pred - obs
    ss = np.sum((obs - obs.mean()) ** 2)
    bias = float(np.mean(e / obs) * 100.0)
    mape = float(np.mean(np.abs(e / obs)) * 100.0)
    r2 = float(1.0 - np.sum(e ** 2) / ss) if ss > 0 else np.nan
    return bias, mape, r2


def load_all_metrics():
    """9 场地 × 6 方法共同有效指标。返回 {site: {method: (bias, mape, r2)}}。"""
    out = {s: {} for s in ALL_SITES}

    # ---- 7 个主场地：逐点 CSV ----
    pts = pd.read_csv(paths.generated("validation", "all_sites_points.csv"))
    for site, g in pts.groupby("site"):
        if site not in out:
            continue
        ok = g["obs_qp"].notna().to_numpy()
        for k in METHODS:
            ok &= g[PRED_COL[k[0]]].notna().to_numpy()
        g = g[ok]
        for k, _lab, _c in METHODS:
            out[site][k] = metrics_of(g["obs_qp"], g[PRED_COL[k]])

    # ---- Niazi2014 / ICL2015：逐桩 CSV（长表：桩 × method × predicted） ----
    for site, csv in (("Niazi2014", "Niazi2014_metrics.csv"),
                      ("ICL2015", "ICL2015_metrics.csv")):
        df = pd.read_csv(paths.generated("validation", csv))
        key = "sheet" if "sheet" in df.columns else "site"
        piv = df.pivot_table(index=[key, "pile"], columns="method",
                             values="predicted")
        obs = df.drop_duplicates([key, "pile"]).set_index([key, "pile"])[
            "measured"]
        piv = piv.join(obs)
        piv = piv.dropna(subset=list(PRED_COL) + ["measured"])
        for k, _lab, _c in METHODS:
            out[site][k] = metrics_of(piv["measured"], piv[k])

    return out


# ------------------------------------------------------- 图 1 按土性 2×2
def load_group_points(sites):
    """把若干场地的共同有效样本池化成一个长表。

    返回 DataFrame[site, measured, proposed, koppejan, ...]（六方法均有限）。
    """
    pts = pd.read_csv(paths.generated("validation", "all_sites_points.csv"))
    frames = []
    for site in sites:
        if site in ("Niazi2014", "ICL2015"):
            df = pd.read_csv(paths.generated("validation", f"{site}_metrics.csv"))
            key = "sheet" if "sheet" in df.columns else "site"
            piv = df.pivot_table(index=[key, "pile"], columns="method",
                                 values="predicted")
            obs = df.drop_duplicates([key, "pile"]).set_index(
                [key, "pile"])["measured"]
            piv = piv.reindex(columns=list(PRED_COL)).join(obs)
            piv = piv.reset_index(drop=True)
            piv["site"] = site
            frames.append(piv)
        else:
            g = pts[pts["site"] == site].rename(columns={"obs_qp": "measured"})
            g = g.rename(columns={v: k for k, v in PRED_COL.items()})
            frames.append(g[["site", "measured"] + list(PRED_COL)])
    d = pd.concat(frames, ignore_index=True)
    return d.dropna(subset=["measured"] + list(PRED_COL))


def site_equal_metrics(d, sites):
    """场地等权：每个场地内算 bias / MAPE，再对组内场地取均值。"""
    out = {}
    for k in PRED_COL:
        bs, mps = [], []
        for site in sites:
            g = d[d["site"] == site]
            b, mape, _r2 = metrics_of(g["measured"], g[k])
            bs.append(b)
            mps.append(mape)
        out[k] = (float(np.nanmean(bs)), float(np.nanmean(mps)))
    return out


def plot_soil_groups():
    """2×2：上排 1:1 误差图（只画本文方法），下排六方法 bias / MAPE 双柱。

    2026-11-17 用户要求按土性拆成砂土 / 黏土两分类，取代原 3×3 场地九宫格：
      (a)(c) 砂土组（3 场地）；(b)(d) 黏土组（5 场地）。
      误差图为逐点池化样本；柱状为**场地等权**口径（先场内再组内均值）。
      不标 n；R² 不入本图。
    """
    from matplotlib.patches import Patch

    keys = [m[0] for m in METHODS]
    x = np.arange(len(keys), dtype=float)
    tags = ["(a)", "(b)", "(c)", "(d)"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 11.0))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.955, bottom=0.075,
                        wspace=0.22, hspace=0.24)

    for gi, (gname, sites, cfg) in enumerate(GROUPS):
        d = load_group_points(sites)
        gm = site_equal_metrics(d, sites)

        # ---------- 上排：1:1 误差图（本文方法） ----------
        ax = axes[0][gi]
        lo, hi = cfg["err_lim"]
        ref = np.linspace(lo, hi, 200)
        ax.fill_between(ref, ref * 0.75, ref * 1.25, color="grey", alpha=0.15,
                        lw=0, zorder=1)
        ax.plot(ref, ref, "-", color="black", lw=1.0, zorder=2)
        ax.plot(ref, ref * 1.25, "--", color="grey", lw=0.8, zorder=2)
        ax.plot(ref, ref * 0.75, "--", color="grey", lw=0.8, zorder=2)
        m = np.isfinite(d["measured"]) & np.isfinite(d["proposed"])
        dec = cfg["decim"]
        ax.plot(d["proposed"][m].to_numpy()[::dec],
                d["measured"][m].to_numpy()[::dec], "o", mfc="none",
                mec=C_ERR, mew=0.9, ms=cfg["ms"], ls="none", zorder=4,
                alpha=0.85)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks(np.arange(lo, hi + 1e-9, cfg["err_step"]))
        ax.set_yticks(np.arange(lo, hi + 1e-9, cfg["err_step"]))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"预测 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                      fontname=ps.FONT_CN, labelpad=8)
        ax.set_ylabel(r"实测 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                      fontname=ps.FONT_CN, labelpad=8)
        ps.apply_base_style(ax, invert_y=False, add_tip_label=False)

        # ---------- 下排：六方法 bias / MAPE 双柱（场地等权） ----------
        axb = axes[1][gi]
        axb.axvspan(-0.45, 0.45, color="0.90", zorder=0, lw=0)  # 本文方法底纹带
        bv = np.array([gm[k][0] for k in keys], float)
        mv = np.array([gm[k][1] for k in keys], float)
        axb.bar(x - BAR_OFF, bv, width=BAR_W, color=C_BIAS, edgecolor="black",
                linewidth=BAR_LW, zorder=3)
        axb.bar(x + BAR_OFF, mv, width=BAR_W, color=C_MAPE, edgecolor="black",
                linewidth=BAR_LW, zorder=3)
        axb.axhline(0, color="black", lw=1.0, zorder=4)
        axb.grid(axis="y", ls=":", color="grey", lw=1.0, alpha=0.8, zorder=1)
        axb.set_xlim(-0.5, len(keys) - 0.5)
        axb.set_ylim(*cfg["ylim"])
        axb.set_yticks(np.arange(cfg["ylim"][0],
                                 cfg["ylim"][1] + 1e-9, cfg["ystep"]))
        axb.set_xticks(x)
        axb.set_xticklabels([lab for _k, lab, _c in METHODS],
                            rotation=30, ha="right")
        plt.setp(axb.get_xticklabels(), fontsize=10.0,
                 fontfamily=["Times New Roman", "SimSun"])
        axb.set_ylabel(r"$\mathrm{bias}\ /\ \mathrm{MAPE}\ (\%)$",
                       fontsize=12, labelpad=6)
        plt.setp(axb.get_yticklabels(), fontfamily="Times New Roman")
        for sp in axb.spines.values():
            sp.set_linewidth(1.5)
        axb.tick_params(axis="both", labelsize=10.0, pad=4,
                        direction="out", width=1.0, length=4)
        leg = axb.legend(handles=[Patch(facecolor=C_BIAS, edgecolor="black",
                                       linewidth=BAR_LW,
                                       label=r"$\mathrm{bias}$"),
                                  Patch(facecolor=C_MAPE, edgecolor="black",
                                        linewidth=BAR_LW,
                                        label=r"$\mathrm{MAPE}$")],
                         loc="upper right", frameon=True, fontsize=10.0,
                         handlelength=1.6, borderpad=0.4, labelspacing=0.35)
        leg.get_frame().set_linewidth(1.0)

        # 组名标题 + 面板标号（右上角，避开左上角图例）
        for a in (ax, axb):
            t = a.set_title(gname, fontsize=12.5, pad=7)
            plt.setp(t, fontfamily=["Times New Roman", "SimSun"])

    for a, tag in zip(axes.ravel(), tags):
        a.text(0.025, 0.975, tag, transform=a.transAxes, ha="left", va="top",
               fontsize=11.5, zorder=10)

    ps.save(fig, OUT_GROUPS, dpi=300, bbox=None)
    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "soil_group_summary.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=120, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    print("已保存", OUT_GROUPS)


# --------------------------------------------------------- 图 2 六方法柱状
def plot_methods(all_m):
    """3×3 场地九宫格：每格 x = 6 方法，每方法 bias / MAPE 两根柱（2026-11-17 重做）。

    原三面板（bias / MAPE / R² 各一块）按用户要求改为「按场地排布」的九宫格；
    R² 已从本图去掉（量纲与 % 不同轴，且未纳入本图），只留同量纲的 bias 与
    MAPE 共用统一纵轴，便于跨场地横向比较。
    本文方法柱组加浅灰底纹带；柱顶数值标注已按用户要求全部去掉。
    """
    from matplotlib.patches import Patch

    keys = [m[0] for m in METHODS]
    x = np.arange(len(keys), dtype=float)

    fig, axes = plt.subplots(3, 3, figsize=(11.0, 11.0))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.955, bottom=0.055,
                        wspace=0.10, hspace=0.20)

    for ri, (_row_lab, sites) in enumerate(ROWS):
        for ci, (site, label) in enumerate(sites):
            ax = axes[ri][ci]
            ax.set_box_aspect(1)                # 每格正方形
            ax.axvspan(-0.45, 0.45, color="0.90", zorder=0, lw=0)  # 本文方法底纹带
            b = np.array([all_m[site][k][0] for k in keys], float)
            mape = np.array([all_m[site][k][1] for k in keys], float)
            ax.bar(x - BAR_OFF, b, width=BAR_W, color=C_BIAS, edgecolor="black",
                   linewidth=BAR_LW, zorder=3)
            ax.bar(x + BAR_OFF, mape, width=BAR_W, color=C_MAPE,
                   edgecolor="black", linewidth=BAR_LW, zorder=3)
            ax.axhline(0, color="black", lw=1.0, zorder=4)
            ax.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=1)

            ax.set_xlim(-0.5, len(keys) - 0.5)
            ax.set_ylim(*Y_LIM)
            ax.set_yticks(np.arange(Y_LIM[0], Y_LIM[1] + 1e-9, Y_STEP))
            ax.set_xticks(x)
            if ri == 2:                          # 方法名只在下排标（九格同序，避免重复）
                ax.set_xticklabels([lab for _k, lab, _c in METHODS],
                                   rotation=30, ha="right")
                plt.setp(ax.get_xticklabels(), fontsize=9.0,
                         fontfamily=["Times New Roman", "SimSun"])
            else:
                ax.set_xticklabels([])
            for sp in ax.spines.values():
                sp.set_linewidth(1.5)
            ax.tick_params(axis="both", labelsize=9.0, pad=4,
                           direction="out", width=1.0, length=4)
            ax.set_ylabel(r"$\mathrm{bias}\ /\ \mathrm{MAPE}\ (\%)$",
                          fontsize=9.5, labelpad=4)
            plt.setp(ax.get_yticklabels(), fontfamily="Times New Roman")
            title = ax.set_title(label.replace("\n", " "), fontsize=11.5, pad=6)
            plt.setp(title, fontfamily=["Times New Roman", "SimSun"])

    # 图例：第 1 格右上角（两色 + 底纹含义在正文交代）
    leg = axes[0][0].legend(handles=[Patch(facecolor=C_BIAS, edgecolor="black",
                                          linewidth=BAR_LW, label=r"$\mathrm{bias}$"),
                                    Patch(facecolor=C_MAPE, edgecolor="black",
                                          linewidth=BAR_LW, label=r"$\mathrm{MAPE}$")],
                            loc="upper right", frameon=True, fontsize=9.5,
                            handlelength=1.6, borderpad=0.4, labelspacing=0.35)
    leg.get_frame().set_linewidth(1.0)

    ps.save(fig, OUT_METHODS, dpi=300, bbox=None)
    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "all_sites_method_metrics.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=110, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    print("已保存", OUT_METHODS)


# ----------------------------------------------------------------- 主
def main():
    all_m = load_all_metrics()
    # 摘要打印
    print(f"{'场地':<12s}{'n':>4s}  本文 bias      MAPE      R²")
    pts = pd.read_csv(paths.generated("validation", "all_sites_points.csv"))
    for site in ALL_SITES:
        if site in pts["site"].unique():
            g = pts[pts["site"] == site]
            ok = g["obs_qp"].notna()
            for k, *_ in METHODS:
                ok &= g[PRED_COL[k]].notna()
            n = int(ok.sum())
        else:
            csv = ("Niazi2014_metrics.csv" if site == "Niazi2014"
                   else "ICL2015_metrics.csv")
            df = pd.read_csv(paths.generated("validation", csv))
            key = "sheet" if "sheet" in df.columns else "site"
            piv = df.pivot_table(index=[key, "pile"], columns="method",
                                 values="predicted")
            n = int(piv[list(PRED_COL)].notna().all(axis=1).sum())
        b, mape, r2 = all_m[site]["proposed"]
        print(f"{site:<12s}{n:>4d}  {b:+8.1f}%  {mape:7.1f}%  {r2:+7.3f}")

    # 分组摘要（场地等权）
    for gname, sites, _cfg in GROUPS:
        d = load_group_points(sites)
        gm = site_equal_metrics(d, sites)
        print(f"\n[{gname}] 池化 n={len(d)}（{len(sites)} 场地，场地等权）")
        for k, lab, _c in METHODS:
            print(f"    {k:<10s} bias {gm[k][0]:+7.1f}%   MAPE {gm[k][1]:6.1f}%")

    plot_soil_groups()
    plot_methods(all_m)


if __name__ == "__main__":
    ps.set_style()
    main()
