"""
3_apply/clay_niazi2014_cpt_pile.py — Niazi Qb98 数据库黏土桩六方法 qp 预测误差图。

数据来源
--------
    Niazi Qb98 数据库 `0Data/Niazi_dataset/`（用户 2026-11-16 提供）：
    Niazi 博士论文附录 E（95 桩 / 54 场地，PDF 数字化 CPT）+ SELF 工作簿（3 桩）。
    加载与桩筛选见 `0Data/Niazi_dataset/niazi_qb98_data.py`（加载层随数据目录走）。

口径
----
    桩筛选（2026-11-16 用户定，**当日变体比较后采用放宽口径 B1**，详见加载层
    docstring）：
      ① 剔除钻孔桩（DS/CFA/螺杆桩/Bored，70 根）；保留打入/静压闭口实心圆截面
        （CE-S/CE-SC/C-C，14 根）+ **开口桩**（OE-S/OE-SC 3 根，按外径全截面
        折算，同 Kou2018 口径）+ **PTC 1 根**（GEB N1，实测预测比 1.12 为全场
        最准点之一）⇒ 候选 18 根；
      ② 土性按场地土类描述判（粉土归黏土口径），黏土为主场地中桩端落在砂性层/
        界面的桩剔除（UBC PRS 3、TH212 B10038-1、WRBB 1），桩端超 CPT 深度剔除
        （MOTH PRS B、PT LDP）⇒ **黏土组 16 桩**（砂土组用户指示暂不跑）；
      ③ qb 质量：实测（静载反算）14 根 + 多方法均值 2 根（SFBM P13C/P73C）；
      ④ 实测 qp = Qb_kN / (πD²/4) / 1000（开口桩按外径全截面折算）；z_tip = L_m；
      ⑤ qt ≈ qc（面积比修正 <5%）；σ′v 取 γ = 18/γ_sat = 20、zw = 0（黏土窗口
        对 σ′v 钝感；u₂ 含贯入超孔压不可反演水位，正文交代）；
      ⑥ CPT 数字化采样 0.1–0.2 m，重采样 dz = 0.01 m（小径桩窗口 <0.3 m）。
    口径依据：闭口基线 n=7 RMSE 1.36 MPa → B1 n=16 RMSE 1.08 MPa（样本 ×2.3、
    RMSE −21%）；代价是开口桩全截面折算与 ICL2015 排除口径不一致，正文交代。
    误差图口径：六方法共同有效（本文窗口覆盖率 ≥ MIN_COV = 0.80）。
    本文方法：Boussinesq 权重（a = D/2）+ Mo & Yu (2017) CASM 球形孔扩张窗口
    （黏土对称恒定倍数 D），qp = α_LCPC(D)·q_c,avg；其余五方法同 Kou2018 脚本口径。

面板
----
    单图（8.0×7.5）：误差分析 1:1 散点（x = 预测 qp，y = 实测 qp），六方法 × 16 桩；
    ±25% 误差带 + 1:1 线；x、y 轴均 0–10 MPa、间隔 2；散点尺寸 8.0。
    右下角 inset：六方法 RMSE 柱状图（y 轴 0–1.5 MPa、间隔 0.25；柱边线宽 0.8；
    数值标注 Times 10 pt；ylabel 正体 RMSE (MPa)）——2026-11-17 由独立 RMSE 图并入。

输出
----
    图    2Output/05_工程应用/Fig_clay_niazi2014_cpt_pile_error.svg
    数据  0Data/generated/validation/Niazi2014_metrics.csv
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
from methods import prop_window as W
from methods import koppejan as K, lcpc as L, de_border as B, de_beer as DB
from methods.utils import predict_qp as scan_cone

paths.add_data_path()
sys.path.insert(0, os.path.join(paths.DATA_DIR, "Niazi_dataset"))
from niazi_qb98_data import candidates_by_soil

OUT_FIG = paths.output("05_工程应用", "Fig_clay_niazi2014_cpt_pile_error.svg")
OUT_CSV = paths.generated("validation", "Niazi2014_metrics.csv")

# 五文献方法 α（本文 α 由 W.proposed_at 按黏土自动取 α_LCPC(D)）
ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
TIP_WINDOW_HALF = 2.0      # 桩端单点 preds 的局部扫描半宽（同 ICL2015 口径）
STEP = 0.02
ERR_X = (0.0, 10.0)        # x 轴：0–10 MPa、间隔 2（2026-11-17 用户指定）
ERR_Y = (0.0, 10.0)        # y 轴：0–10 MPa、间隔 2（2026-11-17 用户指定）
ERR_STEP = 2.0
MS_SCATTER = 8.0           # 误差图散点尺寸（2026-11-17 用户定为 8.0）
RMS_LIM = (0.0, 1.5)       # inset RMSE 轴：0–1.5 MPa、间隔 0.25
FONT_CN = FontProperties(family="SimSun", size=12, math_fontfamily="stix")
FONT_LEG = FontProperties(family="SimSun", size=9.5, math_fontfamily="stix")
FONT_TICK = FontProperties(family="SimSun", size=9.0, math_fontfamily="stix")
FONT_NUM = FontProperties(family="Times New Roman", size=8.0,
                          math_fontfamily="stix")
FONT_NOTE = FontProperties(family="SimSun", size=8.0, math_fontfamily="stix")
FONT_IN_NUM = FontProperties(family="Times New Roman", size=10.0,
                             math_fontfamily="stix")
FONT_IN_TICK = FontProperties(family="SimSun", size=8.0, math_fontfamily="stix")

# 六方法样式：key, 图例, 颜色, 线型, 线宽, 散点 marker（同 ICL2015 脚本）
METHODS = [
    ("koppejan",  r"$\mathrm{Koppejan}$",    "#2693A5", "--",  1.0, "s"),
    ("lcpc",      r"$\mathrm{LCPC}$",        "#56A6C8", "-.",  1.0, "^"),
    ("de_border", r"$\mathrm{de\,Boorder}$", "#756BB1", "--",  1.0, "D"),
    ("de_beer",   r"$\mathrm{De\,Beer}$",    "#8296AA", ":",   1.0, "v"),
    ("tl2025",    r"$\mathrm{T&L2025}$",    "#168C83", "-.",  1.2, "*"),
    ("proposed",  "本文方法",                 "#174A7E", "-",   2.0, "o"),
]
STYLE = {m[0]: m[1:] for m in METHODS}
SHORT_NAME = {
    "koppejan":  r"$\mathrm{Koppejan}$",
    "lcpc":      r"$\mathrm{LCPC}$",
    "de_border": r"$\mathrm{de\,Boorder}$",
    "de_beer":   r"$\mathrm{De\,Beer}$",
    "tl2025":    r"$\mathrm{T&L2025}$",
    "proposed":  r"本文",
}


def alpha_icp(D):
    """ICP-05 尺度折减（LCPC 配套）：α = 1 − 0.5·log10(D / 36mm)。"""
    return 1.0 - 0.5 * np.log10(D / 0.036)


def tip_preds(z, qc, D, z_tip, sigma_v):
    """六方法桩端单点预测（±2 m 局部扫描插值；本文方法直算，黏土分支）。"""
    zr = (z_tip - TIP_WINDOW_HALF, z_tip + TIP_WINDOW_HALF)
    zz, qa = K.koppejan_profile(z, qc, D, z_range=zr, step=STEP)
    pred_k = ALPHA_KOPPEJAN * float(np.interp(z_tip, zz, qa))
    zz, qa = L.lcpc_profile(z, qc, D, z_range=zr, step=STEP)
    pred_l = alpha_icp(D) * float(np.interp(z_tip, zz, qa))
    zz, qa = B.de_border_profile(z, qc, D, z_range=zr, step=STEP)
    pred_b = ALPHA_DEBORDER * float(np.interp(z_tip, zz, qa))
    zz, qb = DB.de_beer_profile(z, qc, D, sigma_v_eff=sigma_v(z),
                                gamma_step2=20.0 - 9.81)  # γ_sat=20，水位以下 γ′=10.19
    pred_db = float(np.interp(z_tip, zz, qb)) if len(zz) else float("nan")
    zz, qa = scan_cone(qc, z, D, "tl2018", z_range=zr)
    pred_t = ALPHA_TL2025 * float(np.interp(z_tip, zz, qa))
    pred_p = W.proposed_at(z, qc, z_tip, D, "clay", sigma_v)
    return {"koppejan": pred_k, "lcpc": pred_l, "de_border": pred_b,
            "de_beer": pred_db, "tl2025": pred_t, "proposed": pred_p}


def load_niazi2014():
    """黏土组逐桩预测，返回全部候选与六方法共同有效子集。"""
    cand = candidates_by_soil("clay")   # B1 正式口径（加载层默认 include_open/ptc=True）
    recs = []
    for _, r in cand.iterrows():
        preds = tip_preds(r["z"], r["qc"], r["D"], r["z_tip"], r["sigma_v"])
        recs.append(dict(
            site=r["site"], pile=r["pile"], pile_type=r["pile_type"],
            D=r["D"], z_tip=r["z_tip"],
            measured=r["qp_meas"], Qb_source=r["Qb_source"],
            tip_qt=r["tip_qt"], preds=preds,
        ))
    df = pd.DataFrame([{
        "site": r["site"], "pile": r["pile"], "pile_type": r["pile_type"],
        "D": r["D"],
        "z_tip": r["z_tip"], "measured": r["measured"],
        "Qb_source": r["Qb_source"], "tip_qt": r["tip_qt"],
        **r["preds"]} for r in recs])
    keys = list(STYLE)
    ok = np.logical_and.reduce(
        [np.isfinite(df[k].to_numpy(float)) for k in keys])
    ok &= np.isfinite(df["measured"].to_numpy(float))
    return recs, df, df[ok].reset_index(drop=True)


def rmse_by_method(df):
    """各方法 RMSE（按有效桩等权），返回 {key: (rmse, n_valid)}。"""
    out = {}
    for k in STYLE:
        err = (df[k].to_numpy(float) - df["measured"].to_numpy(float))
        ok = np.isfinite(err)
        val = (float(np.sqrt(np.mean(err[ok] ** 2)))
               if ok.any() else float("nan"))
        out[k] = (val, int(ok.sum()))
    return out


def plot_error(df):
    """1:1 散点误差图 + 右下角 RMSE 柱状 inset（2026-11-17 两张图合并为一张）。"""
    fig, ax = ps.new_figure(8.0, 7.5, nrows=1, ncols=1)

    for key, (label, color, _, _, mk) in STYLE.items():
        xs = df[key].to_numpy(float)
        ys = df["measured"].to_numpy(float)
        m = np.isfinite(xs) & np.isfinite(ys)
        ax.plot(xs[m], ys[m], mk, mfc="none", mec=color, mew=0.9,
                ms=MS_SCATTER, label=label, ls="none", zorder=4, alpha=0.85)

    lo_x, hi_x = ERR_X
    lo_y, hi_y = ERR_Y
    ref = np.linspace(0.0, max(hi_x, hi_y), 100)
    ax.fill_between(ref, ref * 0.75, ref * 1.25, color="grey", alpha=0.15,
                    lw=0, zorder=1)
    ax.plot(ref, ref, "-", color="black", lw=1.0, zorder=2,
            label=r"$\mathrm{1:1}$线")
    ax.plot(ref, ref * 1.25, "--", color="grey", lw=0.8, zorder=2,
            label=r"$\mathrm{\pm 25\%}$误差带")
    ax.plot(ref, ref * 0.75, "--", color="grey", lw=0.8, zorder=2)

    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(lo_y, hi_y)
    ax.set_xticks(np.arange(lo_x, hi_x + 1e-9, ERR_STEP))
    ax.set_yticks(np.arange(lo_y, hi_y + 1e-9, ERR_STEP))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"预测 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ax.set_ylabel(r"实测 $q_p$ ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    leg = ax.legend(loc="upper left", frameon=True, prop=FONT_LEG, fontsize=9,
                    ncol=2, columnspacing=1.2, handletextpad=0.5)
    leg.get_frame().set_linewidth(1.0)

    # ---- 右下角 inset：六方法 RMSE 柱状（2026-11-17 由独立图并入） ----
    rmse = rmse_by_method(df)
    keys = list(STYLE)
    vals = [rmse[k][0] for k in keys]
    x = np.arange(len(keys))
    axin = ax.inset_axes([0.55, 0.07, 0.42, 0.30])
    axin.set_facecolor("white")
    axin.bar(x, vals, width=0.62, color=[STYLE[k][1] for k in keys],
             edgecolor="black", linewidth=0.8, zorder=3)
    for xi, v in zip(x, vals):
        axin.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom",
                  fontproperties=FONT_IN_NUM, zorder=4)
    axin.set_xticks(x)
    axin.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right")
    axin.set_ylabel(r"$\mathrm{RMSE}\ (\mathrm{MPa})$", fontsize=10, labelpad=4)
    axin.set_ylim(*RMS_LIM)
    axin.set_yticks(np.arange(RMS_LIM[0], RMS_LIM[1] + 1e-9, 0.25))
    axin.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=0)
    for sp in axin.spines.values():
        sp.set_linewidth(0.8)
    axin.tick_params(axis="both", labelsize=7.5, pad=2)
    plt.setp(axin.get_xticklabels(), fontsize=8.0,
             fontfamily=["Times New Roman", "SimSun"])

    fig.tight_layout()
    ps.save(fig, OUT_FIG, dpi=300, bbox=None)
    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "clay_niazi2014_cpt_pile_error.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    print(f"已保存 {OUT_FIG}")


def main():
    _recs, df_all, df = load_niazi2014()
    print(f"黏土组候选桩 {len(df_all)} 根 → 六方法共同有效 {len(df)} 根")
    print(df_all[["pile", "site", "D", "z_tip", "measured"]].to_string())
    plot_error(df)

    # 逐桩明细 CSV
    rows = []
    for _, r in df_all.iterrows():
        for key, (label, *_rest) in STYLE.items():
            pr = r[key]
            rows.append(dict(site=r["site"], pile=r["pile"],
                             pile_type=r["pile_type"], method=key,
                             D=r["D"], z_tip=r["z_tip"],
                             Qb_source=r["Qb_source"], tip_qt=r["tip_qt"],
                             measured=r["measured"], predicted=pr,
                             ratio=pr / r["measured"] if pr == pr else np.nan))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")

    print(f"\n  六方法 RMSE（黏土组，n = {len(df)}，MPa）：")
    for k, (v, n) in sorted(rmse_by_method(df).items(), key=lambda kv: kv[1][0]):
        print(f"    {k:<10s} {v:5.2f}  (n={n})")
    print(f"\n  本文方法 bias："
          f"{100 * (df['proposed'] / df['measured'] - 1).mean():+.1f}%（n={len(df)}）")
    print(f"  本文方法 MAPE："
          f"{100 * (df['proposed'] / df['measured'] - 1).abs().mean():.1f}%（n={len(df)}）")


if __name__ == "__main__":
    ps.set_style()
    main()
