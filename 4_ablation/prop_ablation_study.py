"""
4_ablation/prop_ablation_study.py — 消融试验（V7 定稿：两组独立变体，大纲 3.3.1/3.3.2）。

设计（2026-11-19 用户多轮迭代定稿，底稿 doc/note_ablation_design.md V7）
------------------------------------------------------------------------
第一组「取多长」——只动窗口长度，权重保持本文 Boussinesq：
    L0  本文窗口（基准，砂 Yang / 黏 Mo&Yu CASM）
    L1  不分土性深度，固定上下各 4D
    L2  不分土性深度，固定上下各 3D
    L3  不分土性深度，固定上下各 3.5D
    分析域：桩端邻域剖面高变异段——q_c 在桩端 ±2D 内的变异系数
    CV = std/mean ≥ 0.52（本批数据的上四分位界 ≈ 0.5197，共 93 点）。
    剖面起伏明显处窗口端点落点才影响代表值；平缓段各档结果趋同、
    无区分度，全部留在 3.4 场地级验证。判据 / 阈值 / 点数在 3.3.1 声明。
第二组「怎么平均」——只动窗内加权方式，窗口保持本文原样：
    W0  本文 Boussinesq 理论曲线（基准）
    W1  窗内算术等权平均
    W2  窗内几何等权平均
    W3  T&L2025 权重原样（z' = s/d_c，d_c = 0.0357 m，含 ρ 自适应）
    分析域：全部 A0 有效点（371 点）——平均方式与剖面是否突变无关。

数据集：6 个自测场地（砂 Duffy2024 / Bittar2022，黏 Zhang2020 / Lehane1994 /
Kou2018 / Lehane2003），场地等权；ICL2015 / Niazi2014 文献数据库排除；
T&L2025 单列 3.3.3（prop_ablation_tl2025.py）。样本冻结：以 A0（= L0/W0）
有效点为准；固定窗过宽越出 CPT 记录边界时该点为 nan 并剔除（掉点见 n 列）。

实现：monkeypatch methods.prop_window.window_fn（固定窗）与
methods.prop_kernel.weight_s / qc_avg_window（W1/W2/W3），跑完恢复。
W3 的 T&L 核为数据相关自适应权重（对 q_c 非线性），窗口/覆盖率/最少
点数逻辑逐行复制 qc_avg_window，不动真相源。

输出
----
    0_Data/generated/validation/ablation_metrics.csv        逐变体 × 逐场地指标长表
    5_Output/06_parameter_analysis/Fig_prop_ablation_study.svg        图 3-6：2×2 柱图
        （行 = 取多长 / 怎么平均，列 = 砂土组 / 黏土组；无子图标题，
          横轴档位 L0~L3 / W0~W3；正方形版面；柱描边线宽 1.5）
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "3_apply"))

import paths
from methods import plot_style as ps
from methods import tl2025 as T

import all_sites_export as E
import methods.m02_proposed.prop_window as W
import methods.m02_proposed.prop_kernel as P

OUT_CSV = paths.generated("validation", "ablation_metrics.csv")
OUT_FIG = paths.output("06_parameter_analysis", "Fig_prop_ablation_study.svg")

SAND = ["Duffy2024", "Bittar2022"]
CLAY = ["Zhang2020", "Lehane1994", "Kou2018", "Lehane2003"]
SITES = SAND + CLAY

LEN_KINDS = ["L0", "L1", "L2", "L3"]
LEN_FIXED = {"L1": 4.0, "L2": 3.0, "L3": 3.5}     # 固定半宽（×D）
WT_KINDS = ["W0", "W1", "W2", "W3"]

CV_HALF_D = 2.0    # CV 取样半宽（×D），先验尺度、不随窗口长度变
CV_MIN = 0.52      # 高变异段阈值（本批数据上四分位界 ≈ 0.5197）
DC = 0.0357        # T&L2025 特征长度（一个 CPT 锥径）
N_WIN = 30         # T&L 原口径窗口半宽 = N_WIN·dc

ORIG_WINDOW_FN = W.window_fn
ORIG_WEIGHT_S = P.weight_s
ORIG_QC_AVG = P.qc_avg_window

C_BIAS = "#C65B5B"          # bias 柱（红，与图 3-15/3-16 同口径）
C_MAPE = "#56A6C8"          # MAPE 柱（蓝）
BAR_W = 0.36
BAR_LW = 1.5                # 柱描边线宽（2026-11-19 用户定）

# 逐点桩径（Duffy2024 逐桩不同，其余为场地模块常量）
D_FIX = {"Bittar2022": 0.065, "Zhang2020": 0.40,
         "Lehane1994": 0.102, "Kou2018": 0.40,
         "Lehane2003": float(np.sqrt(4 * 0.35 ** 2 / np.pi))}


# ------------------------------------------------------------ 变体算子
def _qc_avg_geo(depth, qc, z_tip, D, h_up, h_dn, min_points=5):
    """W2：窗内几何等权平均（exp(∫ln q_c dz / ∫dz)）。

    窗口选取、覆盖率、最少点数逻辑逐行复制 prop_kernel.qc_avg_window，
    仅把加权算术 reduce 换成等权几何 reduce——不动真相源。
    """
    z = np.asarray(depth, dtype=float)
    q = np.asarray(qc, dtype=float)
    m = np.isfinite(z) & np.isfinite(q) & (q > 0)
    z, q = z[m], q[m]
    if z.size < min_points:
        return float("nan"), 0.0

    h_up = max(float(h_up), 0.0)
    h_dn = max(float(h_dn), 0.0)
    if h_up + h_dn <= 0.0:
        return float("nan"), 0.0

    have = max(0.0, min(z_tip, z.max()) - max(z_tip - h_up, z.min()))
    have += max(0.0, min(z_tip + h_dn, z.max()) - z_tip)
    coverage = float(np.clip(have / (h_up + h_dn), 0.0, 1.0))

    s = z - float(z_tip)
    sel = (s >= -h_up) & (s <= h_dn)
    if int(np.count_nonzero(sel)) < min_points:
        return float("nan"), coverage

    den = float(P._trapz(np.ones_like(z[sel]), z[sel]))
    if den <= 1e-12:
        return float("nan"), coverage
    num = float(P._trapz(np.log(q[sel]), z[sel]))
    return float(np.exp(num / den)), coverage


def _qc_avg_tl(depth, qc, z_tip, D, h_up, h_dn, min_points=5):
    """W3：把 T&L2025 连续衰减核当作本文窗口内的权重（原样 dc 尺度）。

    窗口选取 / 覆盖率 / 最少点数逻辑逐行复制 prop_kernel.qc_avg_window，
    仅把权重从 Boussinesq 换成 T&L 核，并按 trapz 积分归一化（同口径）。
    ⚠ T&L 权重含 ρ = q_c(z)/q_c(z_tip)，是数据相关的自适应权重（本文核
      是纯几何权重），故该算子对 q_c 非线性——这是 T&L 方法本身的特点。
    """
    z = np.asarray(depth, dtype=float)
    q = np.asarray(qc, dtype=float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    if z.size < min_points:
        return float("nan"), 0.0

    h_up = max(float(h_up), 0.0)
    h_dn = max(float(h_dn), 0.0)
    if h_up + h_dn <= 0.0:
        return float("nan"), 0.0

    have = max(0.0, min(z_tip, z.max()) - max(z_tip - h_up, z.min()))
    have += max(0.0, min(z_tip + h_dn, z.max()) - z_tip)
    coverage = float(np.clip(have / (h_up + h_dn), 0.0, 1.0))

    s = z - float(z_tip)
    sel = (s >= -h_up) & (s <= h_dn)
    if int(np.count_nonzero(sel)) < min_points:
        return float("nan"), coverage

    ss = s[sel]
    qq = q[sel]
    q_tip = max(float(np.interp(float(z_tip), z, q)), 1e-6)

    z_prime = ss / DC
    rho = np.clip(qq / q_tip, 1e-6, 1e6)
    w = T.tl2025_filter_weights(z_prime, rho)   # ∑w=1，形状不变

    den = float(P._trapz(w, z[sel]))
    if den <= 1e-12:
        return float("nan"), coverage
    num = float(P._trapz(qq * w, z[sel]))
    return float(num / den), coverage


def apply_variant(kind):
    """应用变体补丁；L0 / W0 时确保为原版。"""
    restore_variant()
    if kind in LEN_FIXED:
        half = LEN_FIXED[kind]

        def patched(soil, depth, qc, D, sigma_v, _h=half, **kw):
            return lambda z_tip: (_h * D, _h * D)
        W.window_fn = patched
    elif kind == "W1":
        P.weight_s = lambda s, D: np.ones_like(np.asarray(s, float))
    elif kind == "W2":
        P.qc_avg_window = _qc_avg_geo
    elif kind == "W3":
        P.qc_avg_window = lambda *a, **k: _qc_avg_tl(*a, **k)


def restore_variant():
    W.window_fn = ORIG_WINDOW_FN
    P.weight_s = ORIG_WEIGHT_S
    P.qc_avg_window = ORIG_QC_AVG


# ------------------------------------------------------------ 逐场地取点
def collect_proposed():
    """逐场地收集 (site, soil, obs_z, obs_q, D, predict)。

    predict(kind) 在当前补丁状态下重算本文方法在观测深度的预测；
    D 为逐点桩径（Duffy2024 逐桩、其余场地常量）。
    """
    out = []

    def add(site, soil, obs_z, obs_q, D_arr, predict):
        out.append(dict(site=site, soil=soil,
                        obs_z=np.asarray(obs_z, float),
                        obs_q=np.asarray(obs_q, float),
                        D=np.asarray(D_arr, float), predict=predict))

    # ---- Zhang2020 ----
    m = E._mod("_s_zhang2020", "clay_zhang2020_cpt_pile.py")
    zq, qc, zm, qm = m.load_p3()

    def pred_zhang(kind, _m=m, _zq=zq, _qc=qc, _zm=zm):
        return _interp_curves(W.proposed_curves(
            _zq, _qc, _m.D, "clay", W.sigma_v_default, step=_m.STEP), _zm)

    add("Zhang2020", "clay", zm, qm, np.full(len(zm), D_FIX["Zhang2020"]),
        pred_zhang)

    # ---- Duffy2024（桩端单点）----
    m = E._mod("_s_duffy2024", "sand_duffy2024_cpt_pile.py")
    recs = m.load_duffy2024()

    def pred_duffy(kind):
        return np.array([W.proposed_at(r["z"], r["qc"], r["z_tip"], r["D"],
                                       "sand", W.sigma_v_duffy2024)
                         for r in recs], float)

    add("Duffy2024", "sand",
        [r["z_tip"] for r in recs], [r["measured"] for r in recs],
        [r["D"] for r in recs], pred_duffy)

    # ---- Bittar2022 / Kou2018 / Lehane2003（curves_all 路径）----
    for alias, fname, site, loader, soil in (
            ("_s_bittar2022", "sand_bittar2022_cpt_pile.py", "Bittar2022",
             "load_bittar2022", "sand"),
            ("_s_kou2018", "clay_kou2018_cpt_pile.py", "Kou2018",
             "load_kou2018", "clay"),
            ("_s_lehane2003", "clay_lehane2003_cpt_pile.py", "Lehane2003",
             "load_lehane2003", "clay")):
        m = E._mod(alias, fname)
        _, _, zg, qg, obs = getattr(m, loader)()
        sv = m.sigma_v_eff(zg)
        oz = np.concatenate([o[0] for o in obs])
        oq = np.concatenate([o[1] for o in obs])
        D = float(m.D_PILE)

        def pred_curve(kind, _m=m, _zg=zg, _qg=qg, _sv=sv, _D=D,
                       _soil=soil, _oz=oz):
            out_curves = _m.curves_all(_zg, _qg, _sv)
            if isinstance(out_curves, tuple):
                out_curves = out_curves[0]
            zz, qp = out_curves["proposed"]
            return np.interp(_oz, zz, qp, left=np.nan, right=np.nan)

        add(site, soil, oz, oq, np.full(len(oz), D), pred_curve)

    # ---- Lehane1994（method_curves 路径）----
    m = E._mod("_s_lehane1994", "clay_lehane1994_cpt_pile.py")
    z, qc, zm, qm = m.load_lehane()
    zr = (float(zm.min()), float(zm.max()))
    D = float(m.D_LEHANE)

    def pred_lehane1994(kind, _m=m, _z=z, _qc=qc, _D=D, _zr=zr, _zm=zm):
        curves = dict((k, (zz, qp)) for k, zz, qp in
                      _m.method_curves(_z, _qc, _D, _zr))
        zz, qp = curves["proposed"]
        return np.interp(_zm, zz, qp, left=np.nan, right=np.nan)

    add("Lehane1994", "clay", zm, qm, np.full(len(zm), D), pred_lehane1994)

    return out


def _interp_curves(curve, zm):
    zz, qp = curve
    return np.interp(zm, zz, qp, left=np.nan, right=np.nan)


# ------------------------------------------------------------ CV 判据
def site_profiles():
    """各场地 CPT 剖面 [(z, qc), ...]，供 CV 计算（与逐点顺序对齐）。"""
    out = {}
    m = E._mod("_s_zhang2020", "clay_zhang2020_cpt_pile.py")
    zq, qc, _zm, _qm = m.load_p3()
    out["Zhang2020"] = [(np.asarray(zq, float), np.asarray(qc, float))]
    m = E._mod("_s_lehane1994", "clay_lehane1994_cpt_pile.py")
    z, qc, _zm, _qm = m.load_lehane()
    out["Lehane1994"] = [(np.asarray(z, float), np.asarray(qc, float))]
    m = E._mod("_s_duffy2024", "sand_duffy2024_cpt_pile.py")
    out["Duffy2024"] = [(np.asarray(r["z"], float), np.asarray(r["qc"], float))
                        for r in m.load_duffy2024()]
    for alias, fname, site, loader in (
            ("_s_bittar2022", "sand_bittar2022_cpt_pile.py", "Bittar2022",
             "load_bittar2022"),
            ("_s_kou2018", "clay_kou2018_cpt_pile.py", "Kou2018",
             "load_kou2018"),
            ("_s_lehane2003", "clay_lehane2003_cpt_pile.py", "Lehane2003",
             "load_lehane2003")):
        m = E._mod(alias, fname)
        _, _, zg, qg, _obs = getattr(m, loader)()
        out[site] = [(np.asarray(zg, float), np.asarray(qg, float))]
    return out


def cv_at(profiles, idx, z_tip, D):
    """桩端 ±CV_HALF_D×D 内 q_c 的变异系数；数据不足返回 nan。

    profiles 为该场地剖面列表；idx 为观测点序号（Duffy2024 逐桩对齐），
    其余单剖面场地直接取 profiles[0]。
    """
    if idx < len(profiles):
        z, q = profiles[idx]
    elif len(profiles) == 1:
        z, q = profiles[0]
    else:
        return np.nan
    m = np.isfinite(z) & np.isfinite(q) & (q > 0)
    z, q = z[m], q[m]
    sel = ((z >= z_tip - CV_HALF_D * D) & (z <= z_tip + CV_HALF_D * D))
    if int(sel.sum()) < 4:
        return np.nan
    qq = q[sel]
    return float(np.std(qq) / np.mean(qq))


# ------------------------------------------------------------ 主流程
def run_ablation():
    recs = collect_proposed()
    prof = site_profiles()

    # 样本冻结：A0（= L0/W0）有效点掩膜，各变体共用
    restore_variant()
    for r in recs:
        r["p_L0"] = np.asarray(r["predict"]("L0"), float)
        r["mask"] = np.isfinite(r["obs_q"]) & np.isfinite(r["p_L0"])

    preds = {"L0": {r["site"]: r["p_L0"] for r in recs}}
    for kind in ["L1", "L2", "L3", "W1", "W2", "W3"]:
        apply_variant(kind)
        preds[kind] = {r["site"]: np.asarray(r["predict"](kind), float)
                       for r in recs}
    restore_variant()

    # 逐点长表（含 CV 判据）
    rows = []
    for r in recs:
        prs = prof[r["site"]]
        for i in range(len(r["obs_z"])):
            if not r["mask"][i]:
                continue
            zt, D = float(r["obs_z"][i]), float(r["D"][i])
            row = dict(site=r["site"], soil=r["soil"], z=zt, D=D,
                       cv=cv_at(prs, i, zt, D), obs=float(r["obs_q"][i]))
            for k in LEN_KINDS:
                row["p_" + k] = float(preds[k][r["site"]][i])
            for k in WT_KINDS[1:]:
                row["p_" + k] = float(preds[k][r["site"]][i])
            rows.append(row)
    pts = pd.DataFrame(rows).dropna(subset=["cv"])
    # 高变异段阈值：取本批数据 CV 的上四分位（≈0.52，即探索阶段的 Q4 下界），
    # 保证与 note_ablation_design.md V7 的 93 点口径逐点一致
    cv_cut = float(pts["cv"].quantile(0.75))
    pts["high"] = pts["cv"] >= cv_cut
    n_high = int(pts["high"].sum())
    print(f"A0 冻结点 {len(pts)}；高变异段（CV ≥ {cv_cut:.4f}≈0.52）"
          f"{n_high} 点")

    # 逐变体 × 逐场地指标（L 组只在高变异段、W 组在全场地）
    out_rows = []
    domains = [("L", LEN_KINDS, True), ("W", WT_KINDS, False)]
    for setname, kinds, only_high in domains:
        for k in kinds:
            col = "p_L0" if k == "W0" else "p_" + k
            sub = pts[pts["high"]] if only_high else pts
            for site in SITES:
                g = sub[sub.site == site].dropna(subset=[col])
                if len(g) == 0:
                    continue
                e = (g[col].to_numpy() - g["obs"].to_numpy()) / g["obs"].to_numpy()
                out_rows.append(dict(set=setname, variant=k, site=site,
                                     soil=g["soil"].iloc[0],
                                     n=int(len(g)), n0=int((sub.site == site).sum()),
                                     bias=float(np.mean(e) * 100),
                                     mape=float(np.mean(np.abs(e)) * 100)))
    df = pd.DataFrame(out_rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("已保存", OUT_CSV)
    return df, pts


def panel_arrays(df, setname, sites):
    """组均值（场地等权）：先场地内、再对组内场地取均值。"""
    bias, mape, npts = [], [], []
    variants = LEN_KINDS if setname == "L" else WT_KINDS
    for k in variants:
        g = df[(df["set"] == setname) & (df["variant"] == k)
               & (df["site"].isin(sites))]
        bias.append(float(g["bias"].mean()))
        mape.append(float(g["mape"].mean()))
        npts.append(int(g["n"].sum()))
    return dict(bias=bias, mape=mape, n=npts)


# ------------------------------------------------------------ 图 3-6
def _bar_panel(ax, labels, data, ylim, yticks):
    x = np.arange(len(labels))
    ax.bar(x - BAR_W / 2, data["bias"], BAR_W, color=C_BIAS,
           edgecolor="black", linewidth=BAR_LW,
           label=r"$\mathrm{bias}$", zorder=3)
    ax.bar(x + BAR_W / 2, data["mape"], BAR_W, color=C_MAPE,
           edgecolor="black", linewidth=BAR_LW,
           label=r"$\mathrm{MAPE}$", zorder=3)
    ax.axhline(0.0, color="0.35", lw=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(r"$\mathrm{bias}\ /\ \mathrm{MAPE}\ (\%)$",
                  fontsize=12, labelpad=6)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    lg = ax.legend(loc="upper right", frameon=True, edgecolor="black",
                   facecolor="white", framealpha=1.0, handlelength=1.6,
                   borderpad=0.4, fontsize=9.5)
    lg.get_frame().set_linewidth(1.0)


def plot_fig(df):
    ps.set_style()
    # 2026-11-19 用户定：正方形版面、无子图标题、横轴 L/W 序号刻度；
    # 布局用 constrained（非紧凑型 tight_layout），间距放宽保持版面疏朗
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 7.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.10,
                                wspace=0.10, hspace=0.16)

    d_ls = panel_arrays(df, "L", SAND)
    d_lc = panel_arrays(df, "L", CLAY)
    d_ws = panel_arrays(df, "W", SAND)
    d_wc = panel_arrays(df, "W", CLAY)

    # 纵轴规格（2026-11-19 用户定；(a) 为容纳 bias −31.8，ylim 下探至 −35）
    _bar_panel(axs[0, 0], LEN_KINDS, d_ls, (-35.0, 40.0),
               np.arange(-30.0, 40.1, 10.0))
    _bar_panel(axs[0, 1], LEN_KINDS, d_lc, (0.0, 80.0),
               np.arange(0.0, 80.1, 20.0))
    _bar_panel(axs[1, 0], WT_KINDS, d_ws, (-30.0, 30.0),
               np.arange(-30.0, 30.1, 10.0))
    _bar_panel(axs[1, 1], WT_KINDS, d_wc, (-30.0, 50.0),
               np.arange(-30.0, 50.1, 20.0))

    for ax, tag in zip(axs.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ps.label_panel(ax, tag)

    if os.environ.get("PREVIEW") == "1":
        prev = os.path.join(ROOT, ".workbuddy", "tmp_preview")
        os.makedirs(prev, exist_ok=True)
        fig.savefig(os.path.join(prev, "Fig_prop_ablation_study.png"), dpi=110)
    ps.save(fig, OUT_FIG, dpi=300, bbox=None)
    print("已保存", OUT_FIG)


def main():
    df, pts = run_ablation()

    print("\n== 高变异段逐档逐场地点数 ==")
    hi = pts[pts["high"]]
    print(hi.groupby(["soil", "site"]).size().to_string())

    print("\n== 第一组 取多长（高变异段，场地等权 bias% / MAPE%）==")
    for gname, sites in (("砂土组", SAND), ("黏土组", CLAY)):
        d = panel_arrays(df, "L", sites)
        for i, k in enumerate(LEN_KINDS):
            print(f"  {k}  {gname}  bias={d['bias'][i]:+.1f}  "
                  f"MAPE={d['mape'][i]:.1f}  n={d['n'][i]}")

    print("\n== 第二组 怎么平均（全场地，场地等权 bias% / MAPE%）==")
    for gname, sites in (("砂土组", SAND), ("黏土组", CLAY)):
        d = panel_arrays(df, "W", sites)
        for i, k in enumerate(WT_KINDS):
            print(f"  {k}  {gname}  bias={d['bias'][i]:+.1f}  "
                  f"MAPE={d['mape'][i]:.1f}  n={d['n'][i]}")

    plot_fig(df)


if __name__ == "__main__":
    main()
