"""
3_apply/sand_bittar2022_cpt_pile.py — 砂土场地（Bittar 2022）桩端阻力预测：六方法对比。

数据
----
    0_Data/Bittar2022/Bittar2022_Fig3.mat   （来源与变量说明见同目录 README.md）
    qc  67 点，z 0.12–3.00 m，锥 B = 35.6 mm
    qp  55 点连续贯入记录，z 0.09–2.89 m
        桩：UWA Shenton Park 风积砂中的模型桩，B = 65 mm（实测 qp 按桩端全截面折算）

场地
----
    UWA Shenton Park 现场试验站，6 m 厚风积砂沉积，试验段取上部约 3 m。
    水位在试验深度以下（σ′ᵥ = 16.7·z，不扣孔压）。
    D = 65 mm 为缩尺模型桩，本案例检验**尺度律**，不代替足尺砂土场地验证。

六方法口径（α 按各方法原配文献）
--------------------------------
    Koppejan    下 0.7D–4D 最小路径 + 上 8D      α = 0.70（NEN 9997-1 打入桩）
    LCPC        ±1.5D 剔极值                     α = ICP-05：1−0.5·log10(D/36mm)
    de Boorder  阻尼余弦 × 刚度比                α = 0.74（Alternative 含残余）
    De Beer     五步逐层修正                     不乘 α（输出即 qb）
    T&L2025     锥尺度滤波                       α = 0.70
    本文        理论窗口（小孔扩张）              α = 0.70（砂土，NEN 9997-1）
    本文方法：Boussinesq 权重（a=D/2）+ 小孔扩张理论窗口，见 methods/m02_proposed/prop_window.py。

两个必须交代的处理
------------------
1. qc 数字化点稀疏（67 点 / 2.9 m），先线性插值重采样到 Δz = D/40 = 1.6 mm（下限 2 mm）。
   目的仅是让核窗口内点数满足 qc_avg 的 min_points = 5 门槛，不引入新信息。
2. σ′ᵥ 按原始 MATLAB 脚本的 γ = 16.7 kN/m³ 线性递增，不扣孔压。

与 Kou2018 的差别
-----------------
    实测 qp 是**沿贯入深度的连续记录**（55 点），不是几个离散桩端停置点，
    故预测-实测按「曲线对曲线」逐点配对，n = 55。

输出（2026-11-17 合并为单坐标区；旧 (a)(b) 双子图版本已废）
----
    图 1  5_Output/05_engineering_application/Fig_sand_bittar2022_cpt_pile_profiles.svg
          单坐标区（7×6，无 (a)(b) 标号、无顶部刻度）：纵轴深度 z 0–3 m（步长 0.5，浅在上）；
          横轴 0–8 MPa（步长 2）同时承载实测 qc（全深度，#303F9F 实线 lw 1.5）、
          本文方法 qp 曲线与实测 qp 空心圆（ms 8）；底部标签
          「qc (MPa) / 桩端阻力 qp (MPa)」
    图 2  5_Output/05_engineering_application/Fig_sand_bittar2022_cpt_pile_bars.svg
          (a) 全场均值柱状：六方法在共同有效样本上的平均预测 qp + 实测均值虚线
              （y 0–5 MPa、步长 1）
          (b) 六方法 RMSE 柱状（共同有效样本；不标 n；y 0–3.0 MPa、步长 0.5）
          两图柱边线宽 1.5，RMSE 轴标签正体
    数据  0_Data/generated/validation/sand_bittar2022_metrics.csv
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

SOIL = "sand"   # 窗口土性分支（methods/prop_window.window_fn）
from methods import prop_phi_cpt as PH
from methods import koppejan as K, lcpc as L, de_border as B, de_beer as DB
from methods.m00_format.utils import predict_qp as scan_cone

MAT = paths.data("Bittar2022", "Bittar2022_Fig3.mat")
OUT_PROFILES = paths.output("05_engineering_application",
                            "Fig_sand_bittar2022_cpt_pile_profiles.svg")
OUT_BARS = paths.output("05_engineering_application", "Fig_sand_bittar2022_cpt_pile_bars.svg")
OUT_CSV = paths.generated("validation", "sand_bittar2022_metrics.csv")

D_PILE = 0.065                 # 模型桩直径（源 .m B_Pile = 0.065）
GAMMA = 16.7                   # kN/m³（源 .m rhow = 1670 kg/m³，无水位）
# 本文 α 由 W.proposed_* 按土性自动取（砂土 0.70、黏土 α_LCPC(D)），
# 见 methods/prop_kernel.alpha_for；下方常量仅用于五文献方法。
ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
Z_RANGE = (0.05, 2.95)         # 实测 qp 0.09–2.89 m，两端各留少量余量
STEP = 0.02

# 图面规格
FIG_SIZE = (7.0, 6.0)          # profiles 画布尺寸（英寸，单坐标区双横轴）
FIG_BARS = (12, 5)             # bars 画布尺寸
Z_LIM = (0.0, 3.0)             # 深度轴范围（浅在上）
Z_TICK = 0.5                   # 深度刻度间隔
MS_OBS = 8.0                   # 实测 qp 散点尺寸（2026-11-17 用户指定）
LEG_FRAME_LW = 1.5             # 图例框线宽
LEG_FRAME_EC = "black"         # 图例框颜色
BAR_LW = 1.5                   # 柱边线宽（2026-11-17 用户指定）
MEAN_LIM = (0.0, 5.0)          # (a) 平均 qp 轴：0–5 MPa、间隔 1
MEAN_STEP = 1.0
RMS_LIM = (0.0, 3.0)           # (b) RMSE 轴：0–3.0 MPa、间隔 0.5
RMS_STEP = 0.5

FONT_CN = FontProperties(family="SimSun", size=10.0, math_fontfamily="stix")
FONT_LEG = FontProperties(family="SimSun", size=9.0, math_fontfamily="stix")
FONT_NUM = FontProperties(family="Times New Roman", size=9.0,
                          math_fontfamily="stix")

C_QC = "#303F9F"               # 实测 qc：深蓝实线（2026-11-15 用户指定口径）
C_OBS = "black"                # 实测 qp：空心圆

QC_LIM = (0.0, 8.0)            # 横轴共用范围（qc ≤6.95、实测 qp ≤6.03、预测 ≤5.96），步长 2

# 六方法：配色 / 线型 / 线宽（与 clay_lehane2003_cpt_pile.py 同一套，深海军蓝冷色系）
# 长虚线、短点划线用 matplotlib 自定义 dash，与标准 '--' / '-.' 明确区分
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


# ----------------------------------------------------------------- 数据
def sigma_v_eff(z):
    """σ′ᵥ (kPa)：γ = 16.7 kN/m³ 线性，不扣孔压（与源 .m 一致）。"""
    return np.clip(GAMMA * np.asarray(z, float), 1.0, None)


def load_bittar2022():
    """读 .mat → (z, qc, z_grid, qc_grid, [(z_obs, qp_obs, label)])。单位 MPa / m。"""
    d = sio.loadmat(MAT)

    a = np.asarray(d["Bittar2022_qc"], float)
    z, qc = a[:, 1], a[:, 0]
    m = np.isfinite(z) & np.isfinite(qc)
    z, qc = z[m], qc[m]
    idx = np.argsort(z)
    z, qc = z[idx], qc[idx]

    obs = []
    b = np.asarray(d["Bittar2022_qp"], float)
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
                                gamma_step2=GAMMA)  # 无水位，γ′ = γ = 16.7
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
    """单坐标区：纵轴深度 z，横轴 0–8 MPa 同时承载 qc 与 qp（共用一个底部刻度）。

    2026-11-17 用户要求把原 (a)(b) 两个子图合并为一张图、去掉 (a)(b) 标号，
    并取消上下两条刻度，只在底部用一个合并标签。qc 与 qp 同为 MPa 量级且
    两者数据域都落在 0–8 MPa（qc ≤ 6.95、实测 qp ≤ 6.03），故可共用同一线性轴。
    """
    z, qc = rec["z"], rec["qc"]
    zz, qp = rec["curves"]["proposed"]
    obs_z, obs_qp = rec["obs_z"], rec["obs_qp"]

    fig, ax = ps.new_figure(*FIG_SIZE, nrows=1, ncols=1)
    fig.subplots_adjust(left=0.135, right=0.965, top=0.965, bottom=0.145)

    ax.set_ylim(Z_LIM[1], Z_LIM[0])
    ax.set_yticks(np.arange(Z_LIM[0], Z_LIM[1] + 1e-9, Z_TICK))
    ln_qc, = ax.plot(qc, z, "-", color=C_QC, lw=1.5, zorder=2,
                     label=r"实测 $q_c$")
    mm = np.isfinite(qp)
    ln_pr, = ax.plot(qp[mm], zz[mm], "-", color=STYLE["proposed"][1],
                     lw=STYLE["proposed"][3], zorder=3, label="本文方法")
    ln_obs, = ax.plot(obs_qp, obs_z, linestyle="None", marker="o", mfc="none",
                      mec=C_OBS, mew=1.0, ms=MS_OBS, zorder=5,
                      label=r"实测 $q_p$")
    ax.set_xlim(*QC_LIM)
    ax.set_xticks(np.arange(QC_LIM[0], QC_LIM[1] + 1e-9, 2.0))
    ax.set_xlabel(r"$q_c$ ($\mathrm{MPa}$) / 桩端阻力 $q_p$ ($\mathrm{MPa}$)",
                  fontsize=11, fontname=ps.FONT_CN, labelpad=7)
    ax.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=11,
                  fontname=ps.FONT_CN, labelpad=7)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)

    # 图例置于中部右侧空白区，避开 qc/qp 曲线与实测点
    lg = ax.legend(handles=[ln_qc, ln_pr, ln_obs], loc="lower left",
                   prop=FONT_LEG, frameon=True, edgecolor=LEG_FRAME_EC,
                   facecolor="white", framealpha=1.0, handlelength=2.4,
                   labelspacing=0.32, borderpad=0.5)
    lg.get_frame().set_linewidth(LEG_FRAME_LW)

    ps.save(fig, OUT_PROFILES, bbox=None)
    print("已保存", OUT_PROFILES)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "sand_bittar2022_cpt_pile_profiles.png")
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
    # ---- (a) 全场均值柱状 ----
    vals = [mean_by_m[k] for k in keys]
    ax_m.bar(x, vals, width=0.62,
             color=[STYLE[k][1] for k in keys],
             edgecolor="black", linewidth=BAR_LW, zorder=3)
    ax_m.axhline(obs_mean, ls="--", color="black", lw=1.5, zorder=4,
                 label=r"实测均值")
    for xi, v in zip(x, vals):
        ax_m.text(xi, v + max(max(vals), obs_mean) * 0.02, f"{v:.2f}",
                  ha="center", va="bottom", fontproperties=FONT_NUM, zorder=5)
    ax_m.set_xticks(x)
    ax_m.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right")
    ax_m.set_ylabel(r"平均 $q_p$ ($\mathrm{MPa}$)", fontsize=11,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_m.set_ylim(*MEAN_LIM)
    ax_m.set_yticks(np.arange(MEAN_LIM[0], MEAN_LIM[1] + 1e-9, MEAN_STEP))
    ax_m.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=0)
    ps.apply_base_style(ax_m, invert_y=False, add_tip_label=False)
    # 中文刻度字体必须放在 apply_base_style 之后设置（其 tick_params 会重置字体）
    plt.setp(ax_m.get_xticklabels(), fontname=ps.FONT_CN, fontsize=9.5)
    ps.label_panel(ax_m, "(a)")
    lg = ax_m.legend(loc="upper right", prop=FONT_LEG, frameon=True,
                     edgecolor=LEG_FRAME_EC, facecolor="white",
                     framealpha=1.0, borderpad=0.5)
    lg.get_frame().set_linewidth(LEG_FRAME_LW)

    # ---- (b) RMSE 柱状（共同有效样本） ----
    rvals = [rmse_by_m[k] for k in keys]
    ax_r.bar(x, rvals, width=0.62,
             color=[STYLE[k][1] for k in keys],
             edgecolor="black", linewidth=BAR_LW, zorder=3)
    for xi, v in zip(x, rvals):
        ax_r.text(xi, v + max(rvals) * 0.02, f"{v:.2f}", ha="center",
                  va="bottom", fontproperties=FONT_NUM, zorder=5)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right")
    ax_r.set_ylabel(r"$\mathrm{RMSE}\ (\mathrm{MPa})$", fontsize=11,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_r.set_ylim(*RMS_LIM)
    ax_r.set_yticks(np.arange(RMS_LIM[0], RMS_LIM[1] + 1e-9, RMS_STEP))
    ax_r.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=0)
    ps.apply_base_style(ax_r, invert_y=False, add_tip_label=False)
    plt.setp(ax_r.get_xticklabels(), fontname=ps.FONT_CN, fontsize=9.5)
    ps.label_panel(ax_r, "(b)")

    ps.save(fig, OUT_BARS, bbox=None)
    print("已保存", OUT_BARS)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "sand_bittar2022_cpt_pile_bars.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    return fig


# ----------------------------------------------------------------- 主
def main():
    z, qc, zg, qg, obs = load_bittar2022()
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
    obs_c = obs_qp[ok]
    preds_c = {k: v[ok] for k, v in preds.items()}

    rows = []
    for k, lab in [("proposed", "本文"), ("koppejan", "Koppejan"),
                   ("lcpc", "LCPC"), ("de_border", "de Boorder"),
                   ("de_beer", "De Beer"), ("tl2025", "T&L2025")]:
        s = stat(preds[k], obs_qp)
        rows.append(dict(method=lab, n=s["n"], bias_pct=s["bias"],
                         rmse_mpa=s["rmse"], mape_pct=s["mape"],
                         r2=s["r2"], ratio=s["ratio"]))

    print(f"== Bittar 2022  D={D_PILE:.3f} m  n_qc={z.size}  n_obs={obs_z.size}"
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
    rmse_by_m = {k: float(np.sqrt(np.mean((preds_c[k] - obs_c) ** 2)))
                 for k in preds_c}
    plot_bars(mean_by_m, obs_mean, rmse_by_m)
    print(f"实测均值 = {obs_mean:.3f} MPa；" +
          "；".join(f"{k} 均值 {mean_by_m[k]:.3f} / RMSE {rmse_by_m[k]:.3f}"
                    for k in ("proposed", "lcpc")))


if __name__ == "__main__":
    main()
