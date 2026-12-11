"""
3_apply/clay_lehane2003_cpt_pile.py — 软黏土场地（Lehane 2003）桩端阻力预测。

数据
----
    0_Data/Lehane2003/Lehane2003_Fig.mat    （来源与变量说明见同目录 README.md）
    qc  252 点，z 0.05–34.52 m，锥 B = 35.6 mm
    qp  102 点连续贯入记录，z 15.04–35.04 m
        桩：Perth 冲积软土中的静压方桩 0.35 m × 0.35 m，等面积等效直径 D = 0.395 m

场地
----
    Perth 地区冲积软土，qc 主体 0.6–3 MPa，夹少量较硬薄层（局部达 26 MPa）。
    γ = 17 kN/m³、地下水位 1.9 m（源 .m 依据 Hight et al. 2003）。

六方法口径（α 按各方法原配文献）
--------------------------------
    Koppejan    下 0.7D–4D 最小路径 + 上 8D      α = 0.70（NEN 9997-1 打入桩）
    LCPC        ±1.5D 剔极值                     α = ICP-05：1−0.5·log10(D/36mm)
    de Boorder  阻尼余弦 × 刚度比                α = 0.74（Alternative 含残余）
    De Beer     五步逐层修正                     不乘 α（输出即 qb）
    T&L2025     锥尺度滤波                       α = 0.70
    本文        理论窗口（小孔扩张）              α = α_LCPC(D)（黏土，2026-11-10 定）
    本文方法：Boussinesq 权重（a=D/2）+ 小孔扩张理论窗口，见 methods/m02_proposed/prop_window.py。

处理口径
--------
1. qc 数字化点稀疏（252 点 / 34.5 m），先线性插值重采样到 Δz = D/40 ≈ 9.9 mm。
   目的仅是让核窗口内点数满足 qc_avg 的 min_points = 5 门槛，不引入新信息。
2. σ′ᵥ：γ = 17 kN/m³，水位 1.9 m（u = 9.81·(z − 1.9)）。
3. 桩为方桩：源 .m 的 "equivalent diameter" B_Pile = sqrt(0.35²/π)/2 = 0.0987 m 实为半径口径
   （等面积圆直径应为其 4 倍），本仓库取 D = sqrt(4·0.35²/π) = 0.395 m。
4. 实测 qp 是沿贯入深度的连续记录（102 点），预测-实测按「曲线对曲线」逐点配对。

图件（2026-11-16 拆分，旧合并图 Fig_clay_lehane2003_cpt_pile.svg 归档）
------------------------------------------------------------------------
    图 1  5_Output/05_engineering_application/Fig_clay_lehane2003_cpt_pile_profiles.svg（12×6 双子图）
          (a) 实测 qc–深度剖面（#303F9F 实线 lw 1.5，x 0–15 MPa 步长 3）；
              深度轴 15–35 m、间隔 5 m，与 (b) 同刻度（2026-11-17 用户指定）
          (b) 本文方法 qp 预测曲线（浅蓝 #4A7CA5）+ 实测 qp 空心圆
              （15–35 m，只画本文方法；标记尺寸 7.2，2026-11-17 放大一倍）
    图 2  5_Output/05_engineering_application/Fig_clay_lehane2003_cpt_pile_bars.svg（12×5 双子图）
          (a) 全场均值柱状：六方法在共同有效样本上的平均预测 qp + 实测均值虚线；
              y 轴 0–3.0 MPa、间隔 0.5
          (b) 六方法 RMSE 柱状（共同有效样本；不标 n）；
              y 轴 0–1.75 MPa、间隔 0.25；柱边线宽 1.5（2026-11-17 用户指定）
    数据  0_Data/generated/validation/clay_lehane2003_metrics.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_kernel as P
from methods import prop_window as W

SOIL = "clay"   # 窗口土性分支（methods/prop_window.window_fn）
from methods import prop_phi_cpt as PH
from methods import koppejan as K, lcpc as L, de_border as B, de_beer as DB
from methods.m00_format.utils import predict_qp as scan_cone

MAT = paths.data("Lehane2003", "Lehane2003_Fig.mat")
OUT_PROFILES = paths.output("05_engineering_application",
                            "Fig_clay_lehane2003_cpt_pile_profiles.svg")
OUT_BARS = paths.output("05_engineering_application",
                        "Fig_clay_lehane2003_cpt_pile_bars.svg")
OUT_CSV = paths.generated("validation", "clay_lehane2003_metrics.csv")

D_PILE = float(np.sqrt(4 * 0.35 ** 2 / np.pi))   # 方桩等面积等效直径 ≈ 0.395 m
GAMMA = 17.0                   # kN/m³（源 .m σv0 = 17·z）
WATER_TABLE = 1.9              # m（源 .m）
# 本文 α 由 W.proposed_* 按土性自动取（黏土 α_LCPC(D)、砂土 0.70），
# 见 methods/prop_kernel.alpha_for；下方常量仅用于五文献方法。
ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
Z_RANGE = (14.9, 35.1)         # 实测 qp 15.04–35.04 m，两端各留少量余量
STEP = 0.02

# 图面规格
FIG_SIZE = (12, 6)             # profiles 画布尺寸（英寸）
FIG_BARS = (12, 5)             # bars 画布尺寸
Z_LIM = (15.0, 35.0)           # 深度轴范围（浅在上），(a)(b) 共用（2026-11-17 用户指定）
Z_LIM_QC = Z_LIM               # (a) 原为 0–35 全深度，2026-11-17 改为与 (b) 同刻度
Z_TICK = 5.0                   # 深度刻度间隔
LEG_FRAME_LW = 1.5             # 图例框线宽
LEG_FRAME_EC = "black"         # 图例框颜色

FONT_CN = FontProperties(family="SimSun", size=10.0, math_fontfamily="stix")
FONT_LEG = FontProperties(family="SimSun", size=9.0, math_fontfamily="stix")
FONT_TICK = FontProperties(family="SimSun", size=9.5, math_fontfamily="stix")
FONT_NUM = FontProperties(family="Times New Roman", size=9.0,
                          math_fontfamily="stix")

C_QC = "#303F9F"               # 实测 qc：深蓝实线（2026-11-15 用户指定口径）
C_QP = "#4A7CA5"               # (b) 本文预测曲线：较 #163A5F 更浅的蓝（2026-11-17 用户指定）
C_OBS = "black"                # 实测 qp：空心圆
C_MEAN = "black"               # 实测均值参考线
MS_OBS = 7.2                   # (b) 实测空心圆标记尺寸（原 3.6，2026-11-17 放大一倍）

QC_LIM = (0.0, 15.0)           # (a) qc x 范围，刻度步长 3
QP_LIM = (0.0, 10.0)           # (b) x 轴 qp 范围，刻度步长 2

# 六方法：配色 / 线型 / 线宽（2026-11-03 用户指定，深海军蓝冷色系）
METHODS = [
    ("proposed",  "本文方法",                  "#163A5F", "-",                1.8),
    ("koppejan",  r"$\mathrm{Koppejan}$",      "#3977A8", "--",               1.3),
    ("lcpc",      r"$\mathrm{LCPC}$",          "#159A9C", "-.",               1.3),
    ("de_border", r"$\mathrm{de\,Boorder}$",   "#8174B5", ":",                1.3),
    ("de_beer",   r"$\mathrm{De\,Beer}$",      "#7295B5", (0, (8, 3)),        1.3),
    ("tl2025",    r"$\mathrm{T&L2025}$",       "#526D82", (0, (4, 1, 1, 1)),  1.3),
]
STYLE = {m[0]: m[1:] for m in METHODS}
SHORT_NAME = {
    "proposed": "本文方法",
    "koppejan": r"$\mathrm{Koppejan}$",
    "lcpc":     r"$\mathrm{LCPC}$",
    "de_border": r"$\mathrm{de\,Boorder}$",
    "de_beer":  r"$\mathrm{De\,Beer}$",
    "tl2025":   r"$\mathrm{T&L2025}$",
}


def _contrast_text(hex_color):
    """按柱色亮度返回可读的标注文字颜色（深色柱配白字，浅色柱配黑字）。"""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.45 else "black"


# ----------------------------------------------------------------- 数据
def sigma_v_eff(z):
    """σ′ᵥ (kPa)：γ = 17 kN/m³，水位 1.9 m（与源 .m 一致）。"""
    z = np.asarray(z, float)
    u = np.where(z > WATER_TABLE, 9.81 * (z - WATER_TABLE), 0.0)
    return np.clip(GAMMA * z - u, 1.0, None)


def load_lehane2003():
    """读 .mat → (z, qc, z_grid, qc_grid, [(z_obs, qp_obs, label)])。单位 MPa / m。"""
    d = sio.loadmat(MAT)

    a = np.asarray(d["Lehane2003_qc"], float)
    z, qc = a[:, 1], a[:, 0]
    m = np.isfinite(z) & np.isfinite(qc)
    z, qc = z[m], qc[m]
    idx = np.argsort(z)
    z, qc = z[idx], qc[idx]

    obs = []
    b = np.asarray(d["Lehane2003_qp"], float)
    zo, qo = b[:, 1], b[:, 0]
    mm = np.isfinite(zo) & np.isfinite(qo)
    order = np.argsort(zo[mm])
    obs.append((zo[mm][order], qo[mm][order], "实测 $q_p$"))

    dz = float(np.clip(D_PILE / 40.0, 0.002, 0.02))
    zg = np.arange(z.min(), z.max() + 1e-9, dz)
    qg = np.interp(zg, z, qc)
    return z, qc, zg, qg, obs


# ------------------------------------------------------------- 预测
def curves_all(zg, qg, sv):
    """六方法 qp(z) 曲线。返回 {key: (z, qp)}。"""
    out = {}

    zz, qp = W.proposed_curves(zg, qg, D_PILE, SOIL, sigma_v_eff,
                               z_range=Z_RANGE, step=STEP)
    out["proposed"] = (zz, qp)

    zz, qa = K.koppejan_profile(zg, qg, D_PILE, z_range=Z_RANGE, step=STEP)
    out["koppejan"] = (zz, ALPHA_KOPPEJAN * qa)

    zz, qa = L.lcpc_profile(zg, qg, D_PILE, z_range=Z_RANGE, step=STEP)
    out["lcpc"] = (zz, P.alpha_lcpc(D_PILE) * qa)

    zz, qa = B.de_border_profile(zg, qg, D_PILE, z_range=Z_RANGE, step=STEP)
    out["de_border"] = (zz, ALPHA_DEBORDER * qa)

    zz, qb = DB.de_beer_profile(zg, qg, D_PILE, sigma_v_eff=sv,
                                gamma_step2=GAMMA - 9.81)  # 水位以下 γ′ = 7.19
    out["de_beer"] = (zz, qb)

    zz, qa = scan_cone(qg, zg, D_PILE, "tl2018", z_range=Z_RANGE)
    out["tl2025"] = (zz, ALPHA_TL2025 * qa)

    return out


def stat(pred, obs):
    """偏差（均值相对误差，%）、RMSE、MAPE、R²、预测/实测中位比。"""
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    m = np.isfinite(pred) & np.isfinite(obs)
    if m.sum() < 2:
        return dict(n=int(m.sum()), bias=np.nan, rmse=np.nan, mape=np.nan,
                    r2=np.nan, ratio=np.nan)
    e = pred[m] - obs[m]
    ss = np.sum((obs[m] - obs[m].mean()) ** 2)
    return dict(n=int(m.sum()),
                bias=float(np.mean(e / obs[m]) * 100.0),
                rmse=float(np.sqrt(np.mean(e ** 2))),
                mape=float(np.mean(np.abs(e / obs[m])) * 100.0),
                r2=float(1.0 - np.sum(e ** 2) / ss) if ss > 0 else np.nan,
                ratio=float(np.median(pred[m] / obs[m])))


# ----------------------------------------------------------------- 图 1 profiles
def plot_profiles(rec):
    """12×6 双子图：(a) qc 全深度剖面；(b) 本文方法 qp 预测 + 实测（15–35 m）。"""
    z, qc = rec["z"], rec["qc"]
    zz, qp = rec["curves"]["proposed"]
    obs_z, obs_qp = rec["obs_z"], rec["obs_qp"]

    fig, (ax_qc, ax_qp) = ps.new_figure(*FIG_SIZE, nrows=1, ncols=2)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.93, bottom=0.11,
                        wspace=0.14)

    # ---- (a) 实测 qc 剖面（深度 15–35 m，与 (b) 同刻度） ----
    ax_qc.set_ylim(Z_LIM[1], Z_LIM[0])
    ax_qc.set_yticks(np.arange(Z_LIM[0], Z_LIM[1] + 1e-9, Z_TICK))
    ax_qc.plot(qc, z, "-", color=C_QC, lw=1.5, zorder=2,
               label=r"实测 $q_c$")
    ax_qc.set_xlim(*QC_LIM)
    ax_qc.set_xticks(np.arange(QC_LIM[0], QC_LIM[1] + 1e-9, 3.0))
    ax_qc.set_xlabel(r"$q_c$ ($\mathrm{MPa}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)
    ax_qc.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)
    ps.apply_base_style(ax_qc, invert_y=False, add_tip_label=False)
    ps.label_panel(ax_qc, "(a)")
    lg_a = ax_qc.legend(loc="upper right", prop=FONT_LEG, frameon=True,
                        edgecolor=LEG_FRAME_EC, facecolor="white",
                        framealpha=1.0, handlelength=2.4, labelspacing=0.32,
                        borderpad=0.5)
    lg_a.get_frame().set_linewidth(LEG_FRAME_LW)

    # ---- (b) 本文方法 qp 预测曲线 + 实测空心圆（15–35 m） ----
    ax_qp.set_ylim(Z_LIM[1], Z_LIM[0])
    ax_qp.set_yticks(np.arange(Z_LIM[0], Z_LIM[1] + 1e-9, Z_TICK))
    mm = np.isfinite(qp)
    ax_qp.plot(qp[mm], zz[mm], "-", color=C_QP,
               lw=STYLE["proposed"][3], zorder=3, label="本文方法")
    ax_qp.plot(obs_qp, obs_z, linestyle="None", marker="o", mfc="none",
               mec=C_OBS, mew=1.1, ms=MS_OBS, zorder=5, label=r"实测 $q_p$")
    ax_qp.set_xlabel(r"桩端阻力 $q_p$ ($\mathrm{MPa}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)
    ax_qp.set_xlim(*QP_LIM)
    ax_qp.set_xticks(np.arange(QP_LIM[0], QP_LIM[1] + 1e-9, 2.0))
    ps.apply_base_style(ax_qp, invert_y=False, add_tip_label=False)
    ps.label_panel(ax_qp, "(b)")
    lg = ax_qp.legend(loc="upper right", prop=FONT_LEG, frameon=True,
                      edgecolor=LEG_FRAME_EC, facecolor="white", framealpha=1.0,
                      handlelength=2.4, labelspacing=0.32, borderpad=0.5)
    lg.get_frame().set_linewidth(LEG_FRAME_LW)

    ps.save(fig, OUT_PROFILES, bbox=None)
    print("已保存", OUT_PROFILES)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "clay_lehane2003_cpt_pile_profiles.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    return fig


# ----------------------------------------------------------------- 图 2 bars
def plot_bars(mean_by_m, obs_mean, rmse_by_m):
    """12×5 双子图：(a) 六方法全场均值柱 + 实测均值虚线；(b) RMSE 柱。不标 n。"""
    keys = [m[0] for m in METHODS]
    fig, (ax_m, ax_r) = ps.new_figure(*FIG_BARS, nrows=1, ncols=2)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.16,
                        wspace=0.16)

    x = np.arange(len(keys))
    # ---- (a) 全场均值柱状（y 轴 0–3.0、间隔 0.5；柱边 1.5，2026-11-17 用户指定） ----
    vals = [mean_by_m[k] for k in keys]
    ax_m.bar(x, vals, width=0.62,
             color=[STYLE[k][1] for k in keys],
             edgecolor="black", linewidth=1.5, zorder=3)
    ax_m.axhline(obs_mean, ls="--", color=C_MEAN, lw=1.5, zorder=4,
                 label=r"实测均值")
    for xi, v in zip(x, vals):
        ax_m.text(xi, v + 0.06, f"{v:.2f}", ha="center",
                  va="bottom", fontproperties=FONT_NUM, zorder=5)
    ax_m.set_xticks(x)
    ax_m.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right")
    ax_m.set_ylabel(r"平均 $q_p$ ($\mathrm{MPa}$)", fontsize=11,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_m.set_ylim(0.0, 3.0)
    ax_m.set_yticks(np.arange(0.0, 3.0 + 1e-9, 0.5))
    ax_m.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=0)
    ps.apply_base_style(ax_m, invert_y=False, add_tip_label=False)
    # 中文刻度字体必须放在 apply_base_style 之后设置（其 tick_params 会重置字体）
    plt.setp(ax_m.get_xticklabels(), fontname=ps.FONT_CN, fontsize=9.5)
    ax_m.text(0.975, 0.975, "(a)", transform=ax_m.transAxes, ha="right",
              va="top", fontsize=11)
    # 图例回左上角；(a) 面板标注移到右上角（2026-11-17 用户指定）
    lg = ax_m.legend(loc="upper left", prop=FONT_LEG, frameon=True,
                     edgecolor=LEG_FRAME_EC, facecolor="white",
                     framealpha=1.0, borderpad=0.5)
    lg.get_frame().set_linewidth(LEG_FRAME_LW)

    # ---- (b) RMSE 柱状（y 轴 0–1.75、间隔 0.25；柱边 1.5，2026-11-17 用户指定） ----
    rvals = [rmse_by_m[k] for k in keys]
    ax_r.bar(x, rvals, width=0.62,
             color=[STYLE[k][1] for k in keys],
             edgecolor="black", linewidth=1.5, zorder=3)
    y_top = 1.75
    for xi, v, k in zip(x, rvals, keys):
        if v > 0.88 * y_top:      # 接近轴顶：数值移入柱内，避免溢出被裁
            ax_r.text(xi, v - 0.03, f"{v:.2f}", ha="center", va="top",
                      fontproperties=FONT_NUM, zorder=5,
                      color=_contrast_text(STYLE[k][1]))
        else:
            ax_r.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                      fontproperties=FONT_NUM, zorder=5)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right")
    ax_r.set_ylabel(r"$\mathrm{RMSE}\ (\mathrm{MPa})$", fontsize=11,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_r.set_ylim(0.0, y_top)
    ax_r.set_yticks(np.arange(0.0, y_top + 1e-9, 0.25))
    ax_r.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=0)
    ps.apply_base_style(ax_r, invert_y=False, add_tip_label=False)
    plt.setp(ax_r.get_xticklabels(), fontname=ps.FONT_CN, fontsize=9.5)
    ps.label_panel(ax_r, "(b)")

    ps.save(fig, OUT_BARS, bbox=None)
    print("已保存", OUT_BARS)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "clay_lehane2003_cpt_pile_bars.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    return fig


# ----------------------------------------------------------------- 主
def main():
    z, qc, zg, qg, obs = load_lehane2003()
    sv = sigma_v_eff(zg)
    curves = curves_all(zg, qg, sv)

    obs_z = np.concatenate([o[0] for o in obs])
    obs_qp = np.concatenate([o[1] for o in obs])
    rec = dict(z=z, qc=qc, curves=curves, obs=obs,
               obs_z=obs_z, obs_qp=obs_qp)

    # 逐方法在实测点上的插值 + 共同有效样本
    preds = {}
    for k in curves:
        zz, qp = curves[k]
        preds[k] = np.interp(obs_z, zz, qp, left=np.nan, right=np.nan)
    ok = np.logical_and.reduce([np.isfinite(preds[k]) for k in preds])
    ok &= np.isfinite(obs_qp)
    z_c, obs_c = obs_z[ok], obs_qp[ok]
    preds_c = {k: v[ok] for k, v in preds.items()}

    rows = []
    for k, lab in [("proposed", "本文"), ("koppejan", "Koppejan"),
                   ("lcpc", "LCPC"), ("de_border", "de Boorder"),
                   ("de_beer", "De Beer"), ("tl2025", "T&L2025")]:
        s = stat(preds[k], obs_qp)
        rows.append(dict(method=lab, n=s["n"], bias_pct=s["bias"],
                         rmse_mpa=s["rmse"], mape_pct=s["mape"],
                         r2=s["r2"], ratio=s["ratio"]))

    print(f"== Lehane 2003  D={D_PILE:.3f} m  n_qc={z.size}  n_obs={obs_z.size}"
          f"  共同有效 n={int(ok.sum())}")
    for r in rows:
        print(f"   {r['method']:<12s} n={r['n']:3d}  偏差={r['bias_pct']:+7.1f}%"
              f"  RMSE={r['rmse_mpa']:6.3f} MPa  MAPE={r['mape_pct']:6.1f}%"
              f"  R²={r['r2']:+7.3f}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("已保存", OUT_CSV)

    plot_profiles(rec)

    # bars 图：共同有效样本上的均值与 RMSE
    mean_by_m = {k: float(np.mean(preds_c[k])) for k in preds_c}
    obs_mean = float(np.mean(obs_c))
    rmse_by_m = {}
    for k in preds_c:
        e = preds_c[k] - obs_c
        rmse_by_m[k] = float(np.sqrt(np.mean(e ** 2)))
    plot_bars(mean_by_m, obs_mean, rmse_by_m)
    print(f"实测均值 = {obs_mean:.3f} MPa；" +
          "；".join(f"{k} 均值 {mean_by_m[k]:.3f} / RMSE {rmse_by_m[k]:.3f}"
                    for k in ("proposed", "lcpc")))


if __name__ == "__main__":
    main()
