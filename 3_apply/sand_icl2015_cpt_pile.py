"""
3_apply/sand_icl2015_cpt_pile.py — ICL 砂土桩数据库六方法 qp 预测误差图。

数据来源
--------
    ICL 砂土桩数据库 `0Data/ICL_sand_2015/`（用户提供，2026-11-12）：
    57 个场地、105 根打入桩（Wuhu / Rio de Janeiro / Blessington / Horstwalde /
    Drammen / Dunkirk / Tokyo Bay 等砂土为主场地），每场地 1–2 个 CPT 孔。
    加载与桩筛选见 `0Data/icl2015_data.py`（数据加载模块随数据目录走）。

口径
----
    桩筛选（详见 `0Data/icl2015_data.py` 模块 docstring）：
      ① 闭口 / 实心桩（方桩 / 圆闭口钢管 / 闭口混凝土 / 八角桩），
        开口桩因端阻面积含 plugging 歧义全部排除；
      ② qb > 0 且桩长完整（排除抗拔桩 QB_DERIVED 与负值）、QB_PARTIAL 排除；
      ③ 实测 qp = qb_kn / A_tip（方桩 A = B²，圆 / 八角桩 A = πD²/4）；
      ④ 桩端深度 z_tip = length_m（桩顶位于地表）。
    误差图口径：**六方法共同有效**的桩（本文窗口覆盖率 ≥ MIN_COV = 0.80，
    桩端超出 CPT 深度或覆盖不足的桩六方法一并剔除，保证同样本量 n = 32）；
    qb 口径含数据库 QS_EST/QB_EST 估算桩（qs:qb = 6:4 拆分），flag 记入 CSV 备查，
    仅实测桩（无 EST 标记，n = 12）的对照 RMSE 在 main 打印。
    本文方法：Boussinesq 权重（a = D/2）+ Yang (2006) 小孔扩张窗口，
    qp = 0.70·q_c,avg（NEN 9997-1）；σ′v 由 icl2015_data 按场地水位给出
    （γ = 18 / γ_sat = 20 kN/m³）。其余五方法同 Duffy2024 脚本口径。

面板
----
    单图（8.0×7.5）：误差分析 1:1 散点（x = 预测 qp，y = 实测 qp），
    六方法 × 32 桩；±25% 误差带 + 1:1 线；x、y 均 0–40 MPa / 步长 10，等比例。
    散点尺寸 8（2026-11-17 用户指定）。
    右下角 inset：六方法 RMSE 柱状（y 轴 0–8 MPa、步长 2；柱边线宽 0.8；
    数值标注 Times 9 pt；ylabel 正体 RMSE (MPa)）——2026-11-17 由独立 RMSE
    图（原 Fig_sand_icl2015_cpt_pile_rmse.svg）并入本图。

输出
----
    图    2Output/05_工程应用/Fig_sand_icl2015_cpt_pile_error.svg
    数据  0Data/generated/validation/ICL2015_metrics.csv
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
from icl2015_data import closed_pile_candidates, load_tables, site_cpt

OUT_FIG = paths.output("05_工程应用", "Fig_sand_icl2015_cpt_pile_error.svg")
OUT_CSV = paths.generated("validation", "ICL2015_metrics.csv")

# 五文献方法 α（本文 α 由 W.proposed_at 按砂土自动取 0.70）
ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
TIP_WINDOW_HALF = 2.0      # 桩端单点 preds 的局部扫描半宽（同 Duffy2024 口径）
STEP = 0.02
ERR_LIM = (0.0, 40.0)      # 两轴：0–40 MPa，步长 10（2026-11-17 用户指定）
ERR_STEP = 10.0
MS_SCATTER = 8.0           # 误差图散点尺寸（2026-11-17 用户指定）
RMS_LIM = (0.0, 8.0)       # inset RMSE 轴：0–8 MPa、步长 2
RMS_STEP = 2.0
FONT_CN = FontProperties(family="SimSun", size=12, math_fontfamily="stix")
FONT_LEG = FontProperties(family="SimSun", size=9.5, math_fontfamily="stix")
FONT_TICK = FontProperties(family="SimSun", size=9.0, math_fontfamily="stix")
FONT_NUM = FontProperties(family="Times New Roman", size=8.0,
                          math_fontfamily="stix")
FONT_NOTE = FontProperties(family="SimSun", size=8.0, math_fontfamily="stix")

# 六方法样式：key, 图例, 颜色, 线型, 线宽, 散点 marker（同 Duffy2024 脚本）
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
    """六方法桩端单点预测（±2 m 局部扫描插值；本文方法直算）。"""
    zr = (z_tip - TIP_WINDOW_HALF, z_tip + TIP_WINDOW_HALF)
    zz, qa = K.koppejan_profile(z, qc, D, z_range=zr, step=STEP)
    pred_k = ALPHA_KOPPEJAN * float(np.interp(z_tip, zz, qa))
    zz, qa = L.lcpc_profile(z, qc, D, z_range=zr, step=STEP)
    pred_l = alpha_icp(D) * float(np.interp(z_tip, zz, qa))
    zz, qa = B.de_border_profile(z, qc, D, z_range=zr, step=STEP)
    pred_b = ALPHA_DEBORDER * float(np.interp(z_tip, zz, qa))
    # De Beer 的 σ′v 用场地应力（排序后与本函数内部重排的剖面配对），
    # Step 2 重度为水位以下 γ′ = 20 − 9.81
    sv_db = np.asarray(sigma_v(z), float)[np.argsort(np.asarray(z, float))]
    zz, qb = DB.de_beer_profile(z, qc, D, z_range=zr,
                                sigma_v_eff=sv_db,
                                gamma_step2=20.0 - 9.81)
    pred_db = float(np.interp(z_tip, zz, qb)) if len(zz) else float("nan")
    zz, qa = scan_cone(qc, z, D, "tl2018", z_range=zr)
    pred_t = ALPHA_TL2025 * float(np.interp(z_tip, zz, qa))
    pred_p = W.proposed_at(z, qc, z_tip, D, "sand", sigma_v)
    return {"koppejan": pred_k, "lcpc": pred_l, "de_border": pred_b,
            "de_beer": pred_db, "tl2025": pred_t, "proposed": pred_p}


def load_icl2015():
    """候选桩逐根预测，返回全部候选与六方法共同有效子集。"""
    _si, _pi, cp = load_tables()
    cand = closed_pile_candidates()
    recs = []
    for _, r in cand.iterrows():
        g = site_cpt(cp, r["sheet"])
        if g is None:
            continue
        z, qc = g
        if r["z_tip"] > float(z.max()):
            continue                       # 桩端超出 CPT 深度
        preds = tip_preds(z, qc, r["D"], r["z_tip"], r["sigma_v"])
        recs.append(dict(
            sheet=r["sheet"], pile=r["pile"], flag=r["flag"], D=r["D"],
            z_tip=r["z_tip"], measured=r["qp_meas"], preds=preds,
        ))
    df = pd.DataFrame([{
        "sheet": r["sheet"], "pile": r["pile"], "flag": r["flag"],
        "D": r["D"], "z_tip": r["z_tip"], "measured": r["measured"],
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
    """1:1 散点 + 右下角 RMSE 柱状 inset（2026-11-17 两张图合并为一张）。"""
    fig, ax = ps.new_figure(8.0, 7.5, nrows=1, ncols=1)

    # 六方法 × n 桩散点：x = 预测，y = 实测（点多，marker 缩小 + 半透明）
    for key, (label, color, _, _, mk) in STYLE.items():
        xs = df[key].to_numpy(float)
        ys = df["measured"].to_numpy(float)
        m = np.isfinite(xs) & np.isfinite(ys)
        ax.plot(xs[m], ys[m], mk, mfc="none", mec=color, mew=0.9,
                ms=MS_SCATTER, label=label, ls="none", zorder=4, alpha=0.85)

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
    leg = ax.legend(loc="upper left", frameon=True, prop=FONT_LEG, fontsize=9,
                    ncol=2, columnspacing=1.2, handletextpad=0.5)
    leg.get_frame().set_linewidth(1.0)

    # ---- 右下角 inset：六方法 RMSE 柱状（2026-11-17 由独立图并入） ----
    rmse = rmse_by_method(df)
    keys = list(STYLE)
    vals = [rmse[k][0] for k in keys]
    x = np.arange(len(keys))
    axin = ax.inset_axes([0.58, 0.05, 0.40, 0.24])
    axin.set_facecolor("white")
    axin.bar(x, vals, width=0.62, color=[STYLE[k][1] for k in keys],
             edgecolor="black", linewidth=0.8, zorder=3)
    for xi, v in zip(x, vals):
        axin.text(xi, v + RMS_LIM[1] * 0.02, f"{v:.2f}", ha="center",
                  va="bottom", fontproperties=FONT_NUM, zorder=4)
    axin.set_xticks(x)
    axin.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right")
    axin.set_ylabel(r"$\mathrm{RMSE}\ (\mathrm{MPa})$", fontsize=10, labelpad=4)
    axin.set_ylim(*RMS_LIM)
    axin.set_yticks(np.arange(RMS_LIM[0], RMS_LIM[1] + 1e-9, RMS_STEP))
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
                           "sand_icl2015_cpt_pile_error.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    print(f"已保存 {OUT_FIG}")


def main():
    _recs, df_all, df = load_icl2015()
    print(f"候选桩 {len(df_all)} 根 → 六方法共同有效 {len(df)} 根")
    plot_error(df)

    # 逐桩明细 CSV（含全部候选与 flag 备查）
    rows = []
    for _, r in df_all.iterrows():
        for key, (label, *_rest) in STYLE.items():
            pr = r[key]
            rows.append(dict(sheet=r["sheet"], pile=r["pile"], method=key,
                             flag=r["flag"], D=r["D"], z_tip=r["z_tip"],
                             measured=r["measured"], predicted=pr,
                             ratio=pr / r["measured"] if pr == pr else np.nan))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")

    print(f"\n  六方法 RMSE（误差图口径：全 qb，n = {len(df)}，MPa）：")
    for k, (v, n) in sorted(rmse_by_method(df).items(), key=lambda kv: kv[1][0]):
        print(f"    {k:<10s} {v:5.2f}  (n={n})")
    strict = df[~df["flag"].str.contains("EST")]
    print(f"\n  对照口径：仅实测 qb（无 QS_EST/QB_EST 标记，n = {len(strict)}，MPa）：")
    for k, (v, n) in sorted(rmse_by_method(strict).items(),
                            key=lambda kv: kv[1][0]):
        print(f"    {k:<10s} {v:5.2f}  (n={n})")
    print(f"\n  本文方法 bias：{100 * (df['proposed'] / df['measured'] - 1).mean():+.1f}%"
          f"（全 qb 口径）")


if __name__ == "__main__":
    ps.set_style()
    main()
