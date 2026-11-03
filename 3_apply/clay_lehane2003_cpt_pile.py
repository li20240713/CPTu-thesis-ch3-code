"""
3_apply/clay_lehane2003_cpt_pile.py — 软黏土场地（Lehane 2003）桩端阻力预测：六方法对比。

数据
----
    0Data/Lehane2003/Lehane2003_Fig.mat    （来源与变量说明见同目录 README.md）
    qc  252 点，z 0.05–34.52 m，锥 B = 35.6 mm
    qp  102 点连续贯入记录，z 15.04–35.04 m
        桩：Perth 冲积软土中的静压方桩 0.35 m × 0.35 m，等面积等效直径 D = 0.395 m

场地
----
    Perth 地区冲积软土，qc 主体 0.6–3 MPa，夹少量较硬薄层（局部达 26 MPa）。
    γ = 17 kN/m³、地下水位 1.9 m（源 .m 依据 Hight et al. 2003）。
    本文核的 Prandtl 塑性机构按砂土建立，本场地属**机构外推**检验，
    结论只能作为适用边界（不是核参数标定数据）。

六方法口径（α 按各方法原配文献）
--------------------------------
    Koppejan    下 0.7D–4D 最小路径 + 上 8D      α = 0.70（NEN 9997-1 打入桩）
    LCPC        ±1.5D 剔极值                     α = ICP-05：1−0.5·log10(D/36mm)
    de Boorder  阻尼余弦 × 刚度比                α = 0.74（Alternative 含残余）
    De Beer     五步逐层修正                     不乘 α（输出即 qb）
    T&L2025     锥尺度滤波                       α = 0.70
    本文        χ = η = 1 无参数基线             α = 0.70
    另跑一条"本文 χ(z)"（φ′ 由 qc 反演 → χ 随深度变），只进指标不进图。

两个必须交代的处理
------------------
1. qc 数字化点稀疏（252 点 / 34.5 m），先线性插值重采样到 Δz = D/40 ≈ 9.9 mm。
   目的仅是让核窗口内点数满足 qc_avg 的 min_points = 5 门槛，不引入新信息。
2. σ′ᵥ：γ = 17 kN/m³，水位 1.9 m（u = 9.81·(z − 1.9)）。
3. 桩为方桩：源 .m 的 "equivalent diameter" B_Pile = sqrt(0.35²/π)/2 = 0.0987 m 实为半径口径
   （等面积圆直径应为其 4 倍），本仓库取 D = sqrt(4·0.35²/π) = 0.395 m。

与 Kou2018 的差别
-----------------
    实测 qp 是**沿贯入深度的连续记录**（102 点），不是几个离散桩端停置点，
    故预测-实测按「曲线对曲线」逐点配对，n = 102。

输出
----
    图   2Output/05_工程应用/Fig_clay_lehane2003_cpt_pile.svg（12×6 双子图）
         (a) 实测 qc（下 x 轴，浅蓝实线 lw=1，0–15 MPa 步长 3）
             + 反演 φ′（上 x 轴，青绿虚线，25–42° 步长 5）；图例 2 项
         (b) 六方法 qp 预测曲线 + 试验数据空心圆（无连线），0–10 MPa 步长 2
         两图共用 15–35 m 深度轴；图例黑框线宽 1.5
    数据 0Data/generated/validation/clay_lehane2003_metrics.csv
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
from methods import prop_phi_cpt as PH
from methods import koppejan as K, lcpc as L, de_border as B, de_beer as DB
from methods.utils import predict_qp as scan_cone

MAT = paths.data("Lehane2003", "Lehane2003_Fig.mat")
OUT_FIG = paths.output("05_工程应用", "Fig_clay_lehane2003_cpt_pile.svg")
OUT_CSV = paths.generated("validation", "clay_lehane2003_metrics.csv")

D_PILE = float(np.sqrt(4 * 0.35 ** 2 / np.pi))   # 方桩等面积等效直径 ≈ 0.395 m
GAMMA = 17.0                   # kN/m³（源 .m σv0 = 17·z）
WATER_TABLE = 1.9              # m（源 .m）
ALPHA_NEN = P.ALPHA_NEN        # 0.70
ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70
Z_RANGE = (14.9, 35.1)         # 实测 qp 15.04–35.04 m，两端各留少量余量
STEP = 0.02

# 图面规格（12×6 双子图，两图共用 15–35 m 深度轴）
FIG_SIZE = (12, 6)             # 画布尺寸（英寸）
Z_LIM = (15.0, 35.0)           # 深度轴范围（浅在上）
Z_TICK = 5.0                   # 深度刻度间隔
LEG_FRAME_LW = 1.5             # 图例框线宽
LEG_FRAME_EC = "black"         # 图例框颜色

FONT_CN = FontProperties(family="SimSun", size=10.0, math_fontfamily="stix")
FONT_LEG = FontProperties(family="SimSun", size=9.0, math_fontfamily="stix")

C_QC = "#5B9BD5"               # 实测 qc：浅蓝实线
C_PHI = "#168C83"              # 反演 φ′：青绿虚线（与 Zhang2020 图 φ′ 同色）
C_OBS = "black"                # 实测 qp：空心圆

QC_LIM = (0.0, 15.0)           # (a) 下 x 轴 qc 范围，刻度步长 3
PHI_LIM = (25.0, 42.0)         # (a) 上 x 轴 φ′ 范围（数据 26.5–39.6°），刻度 5
QP_LIM = (0.0, 10.0)           # (b) x 轴 qp 范围，刻度步长 2

# 六方法：配色 / 线型 / 线宽（2026-11-03 用户指定，深海军蓝冷色系）
# 长虚线、短点划线用 matplotlib 自定义 dash，与标准 '--' / '-.' 明确区分
METHODS = [
    ("proposed",  "本文方法",                  "#163A5F", "-",                1.8),
    ("koppejan",  r"$\mathrm{Koppejan}$",      "#3977A8", "--",               1.3),
    ("lcpc",      r"$\mathrm{LCPC}$",          "#159A9C", "-.",               1.3),
    ("de_border", r"$\mathrm{de\,Boorder}$",   "#8174B5", ":",                1.3),
    ("de_beer",   r"$\mathrm{De\,Beer}$",      "#7295B5", (0, (8, 3)),        1.3),
    ("tl2025",    r"$\mathrm{T&L2025}$",       "#526D82", (0, (4, 1, 1, 1)),  1.3),
]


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
    """六方法 + 本文 χ(z) 的 qp(z) 曲线。返回 {key: (z, qp)}、χ 插值函数、φ′ 剖面。"""
    out = {}

    zz, qp = P.scan_qp(zg, qg, D_PILE, alpha=ALPHA_NEN, chi=1.0, eta=1.0,
                       z_range=Z_RANGE, step=STEP)
    out["proposed"] = (zz, qp)

    zz, qa = K.koppejan_profile(zg, qg, D_PILE, z_range=Z_RANGE, step=STEP)
    out["koppejan"] = (zz, ALPHA_KOPPEJAN * qa)

    zz, qa = L.lcpc_profile(zg, qg, D_PILE, z_range=Z_RANGE, step=STEP)
    out["lcpc"] = (zz, (1.0 - 0.5 * np.log10(D_PILE / 0.036)) * qa)

    zz, qa = B.de_border_profile(zg, qg, D_PILE, z_range=Z_RANGE, step=STEP)
    out["de_border"] = (zz, ALPHA_DEBORDER * qa)

    zz, qb = DB.de_beer_profile(zg, qg, D_PILE, sigma_v_eff=sv)
    out["de_beer"] = (zz, qb)

    zz, qa = scan_cone(qg, zg, D_PILE, "tl2018", z_range=Z_RANGE)
    out["tl2025"] = (zz, ALPHA_TL2025 * qa)

    # 本文 χ(z)：φ′(z) 由 qc 反演，χ 取桩端所在深度处的值（层内为常数）
    f_chi, phi_info = PH.chi_interpolator(zg, qg, smooth_window=0.30, sigma_v=sv)
    zz, qp2 = P.scan_qp(zg, qg, D_PILE, alpha=ALPHA_NEN, eta=1.0,
                        z_range=Z_RANGE, step=STEP, chi_of_z=f_chi)
    out["proposed_chi"] = (zz, qp2)
    return out, f_chi, phi_info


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
    """12×6 双子图，两图共用 15–35 m 深度轴（浅在上）。

    (a) 实测 qc–深度剖面（浅蓝实线 lw=1）：只画 qc，不叠 qp、无参考线、无图例；
    (b) 六方法 qp 预测曲线 + 试验数据空心圆（无连线），图例单框 7 项。
    """
    z, qc = rec["z"], rec["qc"]
    curves, obs = rec["curves"], rec["obs"]
    obs_qp = rec["obs_qp"]

    fig, (ax_qc, ax_qp) = ps.new_figure(*FIG_SIZE, nrows=1, ncols=2)
    # 画布 12×6 in；面板在参考布局（top=0.89 / bottom=0.085）基础上整体上移，
    # 上移后实测底部 x 轴标签超出画布下沿 0.018 in，故再让 0.005 in：
    # top=0.915 / bottom=0.110（上下余量 0.023 / 0.012 in，均不裁切）
    fig.subplots_adjust(left=0.075, right=0.975, top=0.915, bottom=0.11,
                        wspace=0.10)

    for ax in (ax_qc, ax_qp):
        ax.set_ylim(Z_LIM[1], Z_LIM[0])
        ax.set_yticks(np.arange(Z_LIM[0], Z_LIM[1] + 1e-9, Z_TICK))

    # ---- (a) 实测 qc（下轴）+ 反演 φ′（上轴） ----
    ax_qc.plot(qc, z, "-", color=C_QC, lw=1.0, zorder=2,
               label=r"实测 $q_c$")
    ax_qc.set_xlim(*QC_LIM)
    ax_qc.set_xticks(np.arange(QC_LIM[0], QC_LIM[1] + 1e-9, 3.0))
    ax_qc.set_xlabel(r"$q_c$ ($\mathrm{MPa}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)
    ax_qc.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)

    z_phi, phi = rec["phi_z"], rec["phi"]
    # 共享深度轴、独立 x 轴必须用 twiny()：twinx() 共享 x，会把 qc 轴压成 φ 范围
    ax_phi = ax_qc.twiny()
    mz = (z_phi >= Z_LIM[0]) & (z_phi <= Z_LIM[1])
    ax_phi.plot(phi[mz], z_phi[mz], "--", color=C_PHI, lw=1.3, zorder=3,
                label=r"反演 $\varphi'$")
    ax_phi.set_xlim(*PHI_LIM)
    ax_phi.set_xticks(np.arange(PHI_LIM[0], PHI_LIM[1] + 1e-9, 5.0))
    ax_phi.xaxis.tick_top()
    ax_phi.xaxis.set_label_position("top")
    ax_phi.set_xlabel(r"$\varphi'$ ($^{\circ}$)", fontsize=11,
                      fontname=ps.FONT_CN, labelpad=8)
    ax_phi.tick_params(axis="x", labelsize=12, pad=5)

    # ---- (b) 六方法 qp 预测 + 试验数据 ----
    for key, lab, col, ls, lw in METHODS:
        zz, qp = curves[key]
        mm = np.isfinite(qp)
        ax_qp.plot(qp[mm], zz[mm], ls=ls, color=col, lw=lw, label=lab, zorder=3)
    for zo, qo, lab in obs:
        ax_qp.plot(qo, zo, linestyle="None", marker="o", mfc="none",
                   mec=C_OBS, mew=1.0, ms=3.6, zorder=5, label=lab)
    ax_qp.set_xlabel(r"桩端阻力 $q_p$ ($\mathrm{MPa}$)", fontsize=11,
                     fontname=ps.FONT_CN, labelpad=7)
    ax_qp.set_xlim(*QP_LIM)
    ax_qp.set_xticks(np.arange(QP_LIM[0], QP_LIM[1] + 1e-9, 2.0))

    # ---- 统一风格 / 面板标号 ----
    for ax in (ax_qc, ax_qp):
        ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    for sp in ax_phi.spines.values():
        sp.set_linewidth(1.5)
    ax_qp.tick_params(labelleft=False)
    ps.label_panel(ax_qc, "(a)")
    ps.label_panel(ax_qp, "(b)")

    # ---- 图例：(a) qc / φ′ 两项，(b) 六方法 + 试验数据 ----
    h1, l1 = ax_qc.get_legend_handles_labels()
    h2, l2 = ax_phi.get_legend_handles_labels()
    lg_a = ax_qc.legend(h1 + h2, l1 + l2, loc="upper right", prop=FONT_LEG,
                        frameon=True, edgecolor=LEG_FRAME_EC, facecolor="white",
                        framealpha=1.0, handlelength=2.4, labelspacing=0.32,
                        borderpad=0.5)
    lg_a.get_frame().set_linewidth(LEG_FRAME_LW)
    lg_a.get_frame().set_edgecolor(LEG_FRAME_EC)

    lg = ax_qp.legend(loc="upper right", prop=FONT_LEG, frameon=True,
                      edgecolor=LEG_FRAME_EC, facecolor="white", framealpha=1.0,
                      handlelength=2.4, labelspacing=0.32, borderpad=0.5)
    lg.get_frame().set_linewidth(LEG_FRAME_LW)
    lg.get_frame().set_edgecolor(LEG_FRAME_EC)

    ps.save(fig, OUT_FIG, bbox=None)
    print("已保存", OUT_FIG)
    return fig


# ----------------------------------------------------------------- 主
def main():
    z, qc, zg, qg, obs = load_lehane2003()
    sv = sigma_v_eff(zg)
    curves, f_chi, phi_info = curves_all(zg, qg, sv)

    obs_z = np.concatenate([o[0] for o in obs])
    obs_qp = np.concatenate([o[1] for o in obs])
    rec = dict(z=z, qc=qc, curves=curves, obs=obs,
               obs_z=obs_z, obs_qp=obs_qp, f_chi=f_chi,
               phi_z=phi_info["z"], phi=phi_info["phi"])

    rows = []
    for k, lab in [("proposed", "本文"), ("koppejan", "Koppejan"),
                   ("lcpc", "LCPC"), ("de_border", "de Boorder"),
                   ("de_beer", "De Beer"), ("tl2025", "T&L2025"),
                   ("proposed_chi", "本文 χ(z)")]:
        zz, qp = curves[k]
        po = np.interp(obs_z, zz, qp, left=np.nan, right=np.nan)
        s = stat(po, obs_qp)
        rows.append(dict(method=lab, n=s["n"], bias_pct=s["bias"],
                         rmse_mpa=s["rmse"], mape_pct=s["mape"],
                         r2=s["r2"], ratio=s["ratio"]))

    chi_obs = np.array([f_chi(v) for v in obs_z])
    print(f"== Lehane 2003  D={D_PILE:.3f} m  n_qc={z.size}  n_obs={obs_z.size}  "
          f"χ(z_obs) {chi_obs.min():.2f}–{chi_obs.max():.2f}")
    for r in rows:
        print(f"   {r['method']:<12s} n={r['n']:3d}  偏差={r['bias_pct']:+7.1f}%"
              f"  RMSE={r['rmse_mpa']:6.3f} MPa  MAPE={r['mape_pct']:6.1f}%"
              f"  R²={r['r2']:+7.3f}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("已保存", OUT_CSV)

    fig = plot_profiles(rec)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "clay_lehane2003_cpt_pile.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)


if __name__ == "__main__":
    main()
