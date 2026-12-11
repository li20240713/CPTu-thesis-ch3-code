"""
3_apply/clay_kou2018_cpt_pile.py — 黏土场地（Kou 2018）桩端阻力预测：六方法对比。

数据
----
    0_Data/Kou2018/Kou2018_Fig10.mat     （来源与变量说明见同目录 README.md）
    qc  127 点，z 1.70–15.01 m，锥 B = 35.6 mm
    qp  两根试桩各 5 点，桩端深度 2.99 / 5.50 / 8.00 / 11.02 / 13.01 m
        桩：静压开口 PHC 管桩，外径 0.40 m（内径 0.25 m），qp 按外径全截面折算

场地
----
    黏土剖面（局部砂质黏土 / 淤泥质粉质黏土夹层），qc 主体 0.3–5 MPa。
    本文核的 Prandtl 塑性机构按砂土建立，本场地属**机构外推**检验，
    结论只能作为适用边界（不是核参数标定数据）。

六方法口径（α 按各方法原配文献）
--------------------------------
    Koppejan    下 0.7D–4D 最小路径 + 上 8D      α = 0.70（NEN 9997-1 打入桩）
    LCPC        ±1.5D 剔极值                     α = ICP-05：1−0.5·log10(D/36mm)
    de Boorder  阻尼余弦 × 刚度比                α = 0.74（Alternative 含残余）
    De Beer     五步逐层修正                     不乘 α（输出即 qb）
    T&L2025     锥尺度滤波                       α = 0.70
    本文        理论窗口（小孔扩张）              α = α_LCPC(D)（黏土，2026-11-10 定）
    本文方法：Boussinesq 权重（a=D/2）+ 小孔扩张理论窗口，见 methods/m02_proposed/prop_window.py。

两个必须交代的处理
------------------
1. qc 数字化点稀疏（127 点 / 13.3 m），先线性插值重采样到 Δz = D/40 = 0.01 m。
   目的仅是让核窗口内点数满足 qc_avg 的 min_points = 5 门槛，不引入新信息。
2. σ′ᵥ 按原始 MATLAB 脚本的分层重度累加、水位取地面（u = 9.81·z）。

输出（2026-11-16 拆分，旧合并图 Fig_clay_kou2018_cpt_pile.svg 归档）
----
    图 1  5_Output/05_engineering_application/Fig_clay_kou2018_cpt_pile_profiles.svg
          （12×6 双子图，深度轴 0–15 m、间隔 3 m，默认布局）
          (a) 实测 qc–深度剖面 + 桩端深度参考线（点线 lw 1.5）；qc 曲线 #303F9F、
              线宽 1.5，x 轴 0–5 MPa、间隔 1（2026-11-15 用户指定）
          (b) 本文方法 qp 预测曲线 + 两试桩实测点；x 轴 0–3 MPa、间隔 1
    图 2  5_Output/05_engineering_application/Fig_clay_kou2018_cpt_pile_bars.svg
          (a) 全场均值柱状：六方法在共同有效样本（10 点）上的平均预测 qp
              + 实测均值虚线；y 轴 0–1 MPa、间隔 0.2
          (b) 六方法 RMSE 柱状（不标 n）；y 轴 0–0.5 MPa、间隔 0.1
          柱边线宽 1.5（2026-11-17 用户指定）
    数据  0_Data/generated/validation/clay_kou2018_metrics.csv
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

MAT = paths.data("Kou2018", "Kou2018_Fig10.mat")
OUT_PROFILES = paths.output("05_engineering_application",
                            "Fig_clay_kou2018_cpt_pile_profiles.svg")
OUT_BARS = paths.output("05_engineering_application", "Fig_clay_kou2018_cpt_pile_bars.svg")
OUT_CSV = paths.generated("validation", "clay_kou2018_metrics.csv")

D_PILE = 0.40                  # 外径（qp 按外径全截面折算）
# 本文 α 由 W.proposed_* 按土性自动取（黏土 α_LCPC(D)、砂土 0.70），
# 见 methods/prop_kernel.alpha_for；下方常量仅用于五文献方法。
ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
Z_RANGE = (2.80, 13.20)        # 实测桩端 2.99–13.01 m，两端各留 0.2 m
STEP = 0.02

# 图面规格（用户 2026-11-02 指定）
FIG_SIZE = (12, 6)             # 画布尺寸（英寸）
Z_LIM = (0.0, 15.0)            # 深度轴范围（浅在上）
Z_TICK = 3.0                   # 深度刻度间隔
LEG_FRAME_LW = 1.5             # 图例框线宽
LEG_FRAME_EC = "black"         # 图例框颜色

FONT_CN = FontProperties(family="SimSun", size=10.5, math_fontfamily="stix")
FONT_TICK = FontProperties(family="SimSun", size=9.0, math_fontfamily="stix")

# 六方法配色（用户 2026-11-02 指定）
METHODS = [
    ("proposed",  "本文方法",                  "#174A7E", "-",  1.8),
    ("koppejan",  r"$\mathrm{Koppejan}$",      "#6BAED6", "--", 1.4),
    ("lcpc",      r"$\mathrm{LCPC}$",          "#E69F00", "-.", 1.4),
    ("de_border", r"$\mathrm{de\,Boorder}$",   "#9B85B5", "--", 1.3),
    ("de_beer",   r"$\mathrm{De\,Beer}$",      "#999999", ":",  1.5),
    ("tl2025",    r"$\mathrm{T&L2025}$",       "#C65B5B", "-.", 1.4),
]
# 实测两试桩的标记（与方法的颜色/线型互不干扰）
OBS_STYLE = {"试桩 1": ("o", 5.0), "试桩 2": ("s", 4.6)}
STYLE = {m[0]: m[1:] for m in METHODS}
SHORT_NAME = {
    "proposed": "本文方法",
    "koppejan": r"$\mathrm{Koppejan}$",
    "lcpc":     r"$\mathrm{LCPC}$",
    "de_border": r"$\mathrm{de\,Boorder}$",
    "de_beer":  r"$\mathrm{De\,Beer}$",
    "tl2025":   r"$\mathrm{T&L2025}$",
}
FIG_BARS = (12, 5)             # bars 画布尺寸
FONT_NUM = FontProperties(family="Times New Roman", size=9.0,
                          math_fontfamily="stix")


# ----------------------------------------------------------------- 数据
def sigma_v_eff(z):
    """σ′ᵥ (kPa)：原始 MATLAB 脚本的分层重度累加，水位取地面。"""
    z = np.asarray(z, float)
    gam = np.where(z < 5.1, 19.36, np.where(z < 7.6, 18.52,
                    np.where(z < 10.4, 17.07, 19.77)))
    dz = np.diff(z, prepend=z[0])
    return np.clip(np.cumsum(gam * dz) - 9.81 * z, 1.0, None)


def load_kou2018():
    """读 .mat → (z, qc, z_grid, qc_grid, [(z_obs, qp_obs, label)])。单位 MPa / m。"""
    d = sio.loadmat(MAT)

    a = np.asarray(d["Kou2018_qc"], float)
    z, qc = a[:, 1], a[:, 0]
    m = np.isfinite(z) & np.isfinite(qc)
    z, qc = z[m], qc[m]
    idx = np.argsort(z)
    z, qc = z[idx], qc[idx]

    obs = []
    for key, lab in (("Kou2018_qp1", "试桩 1"), ("Kou2018_qp2", "试桩 2")):
        b = np.asarray(d[key], float)
        zo, qo = b[:, 1], b[:, 0]
        mm = np.isfinite(zo) & np.isfinite(qo)
        obs.append((zo[mm], qo[mm], lab))

    dz = float(np.clip(D_PILE / 40.0, 0.002, 0.02))
    zg = np.arange(z.min(), z.max() + 1e-9, dz)
    qg = np.interp(zg, z, qc)
    return z, qc, zg, qg, obs


# ------------------------------------------------------------- 预测
def curves_all(zg, qg, sv):
    """六方法 qp(z) 曲线，返回 {key: (z, qp)}（汇总脚本取 [0]）。"""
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

    zz, qb = DB.de_beer_profile(
        zg, qg, D_PILE, sigma_v_eff=sv,
        gamma_step2=9.0)  # 分层 γ′ = γ − 9.81 的代表值（7.26~9.96）
    out["de_beer"] = (zz, qb)

    zz, qa = scan_cone(qg, zg, D_PILE, "tl2018", z_range=Z_RANGE)
    out["tl2025"] = (zz, ALPHA_TL2025 * qa)

    return out, None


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


# ----------------------------------------------------------------- 图
def plot_profiles(rec):
    """双子图 10×5：(a) 实测 qc–深度剖面，(b) 六方法 qp 曲线 + 两试桩实测点。

    图例分两块：左图「试验数据（qc 剖面 / 桩端深度）」，右图「预测方法」+「试验数据（两试桩）」。
    """
    z, qc, curves, obs = rec["z"], rec["qc"], rec["curves"], rec["obs"]
    obs_z = rec["obs_z"]

    fig, (ax_qc, ax_qp) = ps.new_figure(*FIG_SIZE, nrows=1, ncols=2)
    # 布局：默认 layout（2026-11-17 用户指定，不再用紧凑 tight 引擎）

    z_lo, z_hi = float(obs_z.min()), float(obs_z.max())
    pad = 0.04 * (z_hi - z_lo)
    ztop, zbot = z_lo - pad, z_hi + pad

    # 两图共用的桩端深度参考线（点线，2026-11-15 线宽 1.5），把左右两栏对起来
    for ax in (ax_qc, ax_qp):
        for z0 in obs_z:
            ax.axhline(z0, color="0.45", ls=":", lw=1.5, zorder=1)
        ax.set_ylim(Z_LIM[1], Z_LIM[0])
        ax.set_yticks(np.arange(Z_LIM[0], Z_LIM[1] + 1e-9, Z_TICK))

    # ---- (a) qc 剖面（2026-11-15 用户指定：#303F9F、线宽 1.5、x 轴 0–5 间隔 1） ----
    ax_qc.plot(qc, z, "-", color="#303F9F", lw=1.5, zorder=2,
               label=r"实测 $q_c$")
    ax_qc.plot([], [], ls=":", color="0.45", lw=1.5, label="桩端深度")
    ax_qc.set_xlabel(r"$q_c$ ($\mathrm{MPa}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)
    ax_qc.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)
    ps.apply_base_style(ax_qc, invert_y=False, add_tip_label=False)
    ps.label_panel(ax_qc, "(a)")
    ax_qc.set_xlim(0, 5.0)
    ax_qc.set_xticks(np.arange(0, 5.0 + 1e-9, 1.0))

    # ---- (b) 本文方法 qp + 两试桩实测点（2026-11-16 只画本文方法） ----
    zz, qp = curves["proposed"]
    mm = np.isfinite(qp)
    ax_qp.plot(qp[mm], zz[mm], ls=STYLE["proposed"][2],
               color=STYLE["proposed"][1], lw=STYLE["proposed"][3],
               zorder=3, label="本文方法")
    for zo, qo, lab in obs:
        mk, ms = OBS_STYLE[lab]
        ax_qp.plot(qo, zo, mk, mfc="none", mec="black", mew=1.1, ms=ms,
                   ls="none", zorder=5, label=lab)
    ax_qp.set_xlabel(r"桩端阻力 $q_p$ ($\mathrm{MPa}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)
    ps.apply_base_style(ax_qp, invert_y=False, add_tip_label=False)
    ps.label_panel(ax_qp, "(b)")
    ax_qp.tick_params(labelleft=False)

    # x 轴 0–3 间隔 1（2026-11-15 用户指定）
    ax_qp.set_xlim(0, 3.0)
    ax_qp.set_xticks(np.arange(0, 3.0 + 1e-9, 1.0))

    # ---- 图例（单框三项：本文方法 + 两试桩） ----
    lg = ax_qp.legend(loc="upper right", prop=FONT_CN, frameon=True,
                      edgecolor=LEG_FRAME_EC, facecolor="white",
                      framealpha=1.0, handlelength=2.6, labelspacing=0.35)
    lg.get_frame().set_linewidth(LEG_FRAME_LW)
    lg.get_frame().set_edgecolor(LEG_FRAME_EC)

    ps.save(fig, OUT_PROFILES, bbox=None)
    print("已保存", OUT_PROFILES)
    return fig


# ------------------------------------------------------------- bars 图
def plot_bars(mean_by_m, obs_mean, rmse_by_m):
    """12×5 双子图：(a) 六方法全场均值柱 + 实测均值虚线；(b) RMSE 柱。不标 n。"""
    keys = [m[0] for m in METHODS]
    fig, (ax_m, ax_r) = ps.new_figure(*FIG_BARS, nrows=1, ncols=2)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.16,
                        wspace=0.16)

    x = np.arange(len(keys))
    # ---- (a) 全场均值柱状（y 轴 0–1、间隔 0.2；柱边线宽 1.5，2026-11-17 用户指定） ----
    vals = [mean_by_m[k] for k in keys]
    ax_m.bar(x, vals, width=0.62,
             color=[STYLE[k][1] for k in keys],
             edgecolor="black", linewidth=1.5, zorder=3)
    ax_m.axhline(obs_mean, ls="--", color="black", lw=1.5, zorder=4,
                 label=r"实测均值")
    for xi, v in zip(x, vals):
        ax_m.text(xi, v + 0.02, f"{v:.2f}",
                  ha="center", va="bottom", fontproperties=FONT_NUM, zorder=5)
    ax_m.set_xticks(x)
    ax_m.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right")
    ax_m.set_ylabel(r"平均 $q_p$ ($\mathrm{MPa}$)", fontsize=11,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_m.set_ylim(0.0, 1.0)
    ax_m.set_yticks(np.arange(0.0, 1.0 + 1e-9, 0.2))
    ax_m.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=0)
    ps.apply_base_style(ax_m, invert_y=False, add_tip_label=False)
    # 中文刻度字体必须放在 apply_base_style 之后设置（其 tick_params 会重置字体）
    plt.setp(ax_m.get_xticklabels(), fontname=ps.FONT_CN, fontsize=9.5)
    ps.label_panel(ax_m, "(a)")
    lg = ax_m.legend(loc="upper right", prop=FONT_CN, frameon=True,
                     edgecolor=LEG_FRAME_EC, facecolor="white",
                     framealpha=1.0, borderpad=0.5)
    lg.get_frame().set_linewidth(LEG_FRAME_LW)
    lg.get_frame().set_edgecolor(LEG_FRAME_EC)

    # ---- (b) RMSE 柱状（y 轴 0–0.5、间隔 0.1；柱边线宽 1.5，2026-11-17 用户指定） ----
    rvals = [rmse_by_m[k] for k in keys]
    ax_r.bar(x, rvals, width=0.62,
             color=[STYLE[k][1] for k in keys],
             edgecolor="black", linewidth=1.5, zorder=3)
    for xi, v in zip(x, rvals):
        ax_r.text(xi, v + 0.012, f"{v:.2f}", ha="center",
                  va="bottom", fontproperties=FONT_NUM, zorder=5)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels([SHORT_NAME[k] for k in keys], rotation=30,
                         ha="right")
    ax_r.set_ylabel(r"$\mathrm{RMSE}\ (\mathrm{MPa})$", fontsize=11,
                    fontname=ps.FONT_CN, labelpad=7)
    ax_r.set_ylim(0.0, 0.5)
    ax_r.set_yticks(np.arange(0.0, 0.5 + 1e-9, 0.1))
    ax_r.grid(axis="y", ls=":", color="grey", lw=0.5, alpha=0.7, zorder=0)
    ps.apply_base_style(ax_r, invert_y=False, add_tip_label=False)
    plt.setp(ax_r.get_xticklabels(), fontname=ps.FONT_CN, fontsize=9.5)
    ps.label_panel(ax_r, "(b)")

    ps.save(fig, OUT_BARS, bbox=None)
    print("已保存", OUT_BARS)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "clay_kou2018_cpt_pile_bars.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)
    return fig


# ----------------------------------------------------------------- 主
def main():
    z, qc, zg, qg, obs = load_kou2018()
    sv = sigma_v_eff(zg)
    curves, _phi_info = curves_all(zg, qg, sv)

    obs_z = np.concatenate([o[0] for o in obs])
    obs_qp = np.concatenate([o[1] for o in obs])
    rec = dict(z=z, qc=qc, curves=curves, obs=obs,
               obs_z=obs_z, obs_qp=obs_qp)

    rows = []
    for k, lab in [("proposed", "本文"), ("koppejan", "Koppejan"),
                   ("lcpc", "LCPC"), ("de_border", "de Boorder"),
                   ("de_beer", "De Beer"), ("tl2025", "T&L2025")]:
        zz, qp = curves[k]
        po = np.interp(obs_z, zz, qp, left=np.nan, right=np.nan)
        s = stat(po, obs_qp)
        rows.append(dict(method=lab, n=s["n"], bias_pct=s["bias"],
                         rmse_mpa=s["rmse"], mape_pct=s["mape"],
                         r2=s["r2"], ratio=s["ratio"]))

    print(f"== Kou 2018  D={D_PILE:.2f} m  n_qc={z.size}  n_obs={obs_z.size}")
    for r in rows:
        print(f"   {r['method']:<12s} n={r['n']:2d}  偏差={r['bias_pct']:+7.1f}%"
              f"  RMSE={r['rmse_mpa']:6.3f} MPa  MAPE={r['mape_pct']:6.1f}%"
              f"  R²={r['r2']:+7.3f}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("已保存", OUT_CSV)

    fig = plot_profiles(rec)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "clay_kou2018_cpt_pile.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)

    # bars 图：共同有效样本上的均值与 RMSE
    preds = {}
    for k in curves:
        zz, qp = curves[k]
        preds[k] = np.interp(obs_z, zz, qp, left=np.nan, right=np.nan)
    ok = np.logical_and.reduce([np.isfinite(preds[k]) for k in preds])
    ok &= np.isfinite(obs_qp)
    obs_c = obs_qp[ok]
    preds_c = {k: v[ok] for k, v in preds.items()}
    mean_by_m = {k: float(np.mean(preds_c[k])) for k in preds_c}
    obs_mean = float(np.mean(obs_c))
    rmse_by_m = {k: float(np.sqrt(np.mean((preds_c[k] - obs_c) ** 2)))
                 for k in preds_c}
    plot_bars(mean_by_m, obs_mean, rmse_by_m)
    print(f"共同有效 n={int(ok.sum())}；实测均值 = {obs_mean:.3f} MPa；"
          + "；".join(f"{k} 均值 {mean_by_m[k]:.3f} / RMSE {rmse_by_m[k]:.3f}"
                      for k in ("proposed", "lcpc")))


if __name__ == "__main__":
    main()
