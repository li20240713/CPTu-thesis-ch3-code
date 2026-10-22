"""
lambda_ablation.py — λ 的消融检验（③）：λ 到底值不值得存在？

三工况对比：
    A. 对称核     λ ≡ 0    —— 消融掉非对称，d_s = d_d = d0
    B. 最优常数   λ ≡ λ*   —— 全剖面共用一个常数（网格搜索 NRMSE 最小）
    C. 本文       λ = λ(ρ) —— 逐点由局部 ρ 推导（λ(1)=0，随层间强弱自动切换）
在 Lehane (1994) 黏土与 Zhang (2020) 两个场地上，与实测端阻比对。

说明：
  - 预测值为 q_m（卷积代表值），**未乘 α 折减**，与 validate_lehane/validate_zhang 口径一致；
  - 卷积尺度统一为锥径 d_c = 0.0357 m（methods/utils.py 的 DC_STANDARD），
    窗口 ±15 d_c；与本文"尺度以锥径为准"的主张一致。

输出：2Output/03_参数敏感性/Fig09c_lambda_ablation.svg + lambda_ablation_metrics.csv
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from methods.plot_style import (set_style, apply_base_style, label_panel,
                                save, PALETTE)
from methods.utils import convolve_profile, DC_STANDARD
import paths

set_style()

# ==================== 常量 ====================
HALF_WINDOW_DC = 15.0
SMOOTH = (11, 2)
LAM_SCAN = np.arange(-1.3, 1.31, 0.05)
OUT_DIR = "03_参数敏感性"

C_SYM = PALETTE["grey"]
C_OPT = PALETTE["amber"]
C_PRO = PALETTE["navy"]
C_MEAS = PALETTE["teal"]

FONT_CN = FontProperties(family="SimSun", size=11)


# ==================== 数据 ====================
def load_lehane():
    """Lehane (1994) 黏土场地：qc 剖面 + 实测桩端阻力区间（单位 kPa）。"""
    df = pd.read_excel(paths.data("Lehane_1994", "Lehane1994.xlsx"))
    d = df[["depth3", "qc"]].dropna().sort_values("depth3")
    qb1 = df[["depth1", "qb1"]].dropna().rename(columns={"depth1": "Depth"})
    qb2 = df[["depth2", "qb2"]].dropna().rename(columns={"depth2": "Depth"})
    qb = (pd.merge(qb1, qb2, on="Depth", how="outer")
            .sort_values("Depth").interpolate().ffill().bfill())
    return (d["depth3"].values, d["qc"].values,
            qb["Depth"].values,                       # 实测深度
            (qb["qb1"].values + qb["qb2"].values) / 2.0,   # 实测中线
            qb["qb1"].values, qb["qb2"].values)       # 区间上下界


def load_zhang():
    """Zhang (2020)：qc 剖面 + 实测桩端阻力（单位 MPa）。"""
    df = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    d = df[["depth_m_1", "qc_Mpa"]].dropna().sort_values("depth_m_1")
    m = df[["depth_m_2", "qp_Mpa"]].dropna().sort_values("depth_m_2")
    return (d["depth_m_1"].values, d["qc_Mpa"].values,
            m["depth_m_2"].values, m["qp_Mpa"].values, None, None)


# ==================== 卷积 / 指标 ====================
def run_conv(z, qc, lam):
    """沿深度卷积，返回 (z, qm)。lam: None=逐点 λ(ρ)；数值=常数 λ。"""
    return convolve_profile(z, qc, method="proposed",
                            half_width_dc=HALF_WINDOW_DC,
                            lam=lam, smooth=SMOOTH)


def metrics(y_true, y_pred):
    """返回 (NRMSE, R²(trend), MAE, Bias, RMSE, 去偏 RMSE)。

    为什么要单独看「去偏 RMSE」：
      λ 只改变窗口上下权重分配，对加权均值的**幅值**影响很小；
      而 α 折减尚未施加时，预测与实测之间存在很大的常数 Bias，
      该 Bias 在 NRMSE 中占主导，会把 λ 的细微效应完全稀释掉。
      故另算去均值后的 RMSE：
          RMSE_c = sqrt(mean(((yp − ȳp) − (yt − ȳt))²))
      它只衡量**曲线形状/跟随能力**，与常数 Bias 无关，才是 λ 的真实效应指标。
    """
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    if yt.size < 2:
        return (np.nan,) * 6
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    mae = float(np.mean(np.abs(yp - yt)))
    r = float(np.corrcoef(yp, yt)[0, 1]) if yt.size > 2 else np.nan
    rng = float(yt.max() - yt.min())
    nrmse = rmse / rng if rng > 1e-9 else np.nan
    rmse_c = float(np.sqrt(np.mean(
        ((yp - yp.mean()) - (yt - yt.mean())) ** 2)))
    return nrmse, r * r, mae, float(np.mean(yp - yt)), rmse, rmse_c


def best_constant_lambda(z, qc, mz, my):
    """网格搜索最优常数 λ*（目标：去偏 RMSE 最小）。

    刻意不用含 Bias 的 NRMSE：否则 λ 会退化成"系统性偏差补偿器"——
    把窗口整体上下挪动去凑幅值，最优值必然撞到搜索边界，没有物理意义。
    """
    best, best_v = 0.0, np.inf
    for lam in LAM_SCAN:
        zz, qm = run_conv(z, qc, float(lam))
        v = metrics(my, np.interp(mz, zz, qm))[5]
        if np.isfinite(v) and v < best_v:
            best, best_v = float(lam), v
    return best


# ==================== 主分析 ====================
SHORT = ["对称核", "最优常数", "本文"]


def analyse(tag, z_raw, qc_raw, mz, my, lo, hi, unit):
    """对单个场地跑三工况，返回绘图数据与指标。"""
    z, qm_pro = run_conv(z_raw, qc_raw, None)          # 本文 λ(ρ)
    _, qm_sym = run_conv(z_raw, qc_raw, 0.0)           # 对称 λ=0
    lam_star = best_constant_lambda(z_raw, qc_raw, mz, my)
    _, qm_opt = run_conv(z_raw, qc_raw, lam_star)      # 最优常数

    rows, curves, labels = [], {}, {}
    for short, (full, qm) in zip(
            SHORT, [("对称 λ=0", qm_sym),
                    (f"最优常数 λ*={lam_star:+.2f}", qm_opt),
                    ("本文 λ(ρ)", qm_pro)]):
        nrmse, r2, mae, bias, rmse, rmse_c = metrics(my, np.interp(mz, z, qm))
        rows.append({"场地": tag, "工况": full, "简名": short, "NRMSE": nrmse,
                     "R2_trend": r2, "MAE": mae, "Bias": bias,
                     "RMSE": rmse, "RMSE_debiased": rmse_c, "单位": unit})
        curves[short] = qm
        labels[short] = full
    return {"z": z, "curves": curves, "labels": labels,
            "metrics": pd.DataFrame(rows), "lam_star": lam_star,
            "meas": (mz, my, lo, hi, unit)}


def plot_ablation(results, metrics_df):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.4))
    colors = [C_SYM, C_OPT, C_PRO]
    styles = [":", "--", "-"]

    # ---- (a)(b) 两个场地的曲线对比 ----
    for ax, (tag, pack) in zip(axes[:2], results.items()):
        z, curves, labels = pack["z"], pack["curves"], pack["labels"]
        for (name, qm), c, ls in zip(curves.items(), colors, styles):
            ax.plot(qm, z, color=c, lw=1.6 if ls == "-" else 1.4, ls=ls,
                    label=labels[name])
        # 实测
        mz, my, lo, hi, unit = pack["meas"]
        if lo is not None:
            ax.fill_betweenx(mz, lo, hi, color=C_MEAS, alpha=0.25,
                             label="实测区间")
            ax.scatter((lo + hi) / 2.0, mz, marker="o", s=18,
                       facecolor="none", edgecolor=C_MEAS, linewidths=1.2,
                       label="实测中线")
        else:
            ax.scatter(my, mz, marker="o", s=18, facecolor="none",
                       edgecolor=C_MEAS, linewidths=1.2, label="实测")
        ax.set_ylim(float(np.nanmax(z)), float(np.nanmin(z)))
        apply_base_style(ax,
                         xlabel=rf"$q_m$ $(\mathrm{{{unit}}})$",
                         ylabel=r"$z$ $(\mathrm{m})$",
                         title=tag, invert_y=False, add_tip_label=False)
        ax.legend(loc="upper right", prop=FONT_CN, fontsize=9)
        ax.tick_params(axis="y", which="major", labelsize=10)

    # ---- (c) NRMSE 柱状图 ----
    ax = axes[2]
    tags = list(results.keys())
    names = SHORT
    x = np.arange(len(names))
    w = 0.36
    for k, tag in enumerate(tags):
        sub = metrics_df[metrics_df["场地"] == tag]
        vals = [float(sub[sub["简名"] == n]["RMSE_debiased"].iloc[0])
                for n in names]
        # 画相对对称核的变化百分比：三工况绝对差异不足 2%，直接画绝对值看不出区别
        base = vals[0] if vals[0] > 1e-12 else np.nan
        rel = [(v / base - 1.0) * 100.0 for v in vals]
        bars = ax.bar(x + (k - 0.5) * w, rel, width=w,
                      color=[C_MEAS, C_PRO][k], edgecolor="black",
                      linewidth=1.0, label=tag)
        for b, rv in zip(bars, rel):
            ax.text(b.get_x() + b.get_width() / 2.0, rv,
                    f"{rv:+.1f}%", ha="center",
                    va="bottom" if rv >= 0 else "top", fontsize=9,
                    fontname="Times New Roman")
    # 刻度标签用纯 math（save() 会把所有刻度标签强制为 Times New Roman，
    # 中文刻度会缺字；改为 mathtext 走 stix 字体，与轴标签的中文互不干扰）
    ax.set_xticks(x)
    ax.set_xticklabels([r"$\lambda=0$", r"$\lambda=\lambda^{\ast}$",
                        r"$\lambda=\lambda(\rho)$"], fontsize=11)
    ax.set_ylabel("相对对称核的去偏 RMSE 变化", fontsize=11,
                  fontname="SimSun")
    ax.tick_params(axis="both", which="major", labelsize=10, pad=5,
                   direction="out", width=1.2, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontname("Times New Roman")
    ax.legend(prop=FONT_CN, fontsize=9, loc="upper right")

    for ax, tg in zip(axes, ["(a)", "(b)", "(c)"]):
        label_panel(ax, tg, loc="tl")

    save(fig, paths.output(OUT_DIR, "Fig09c_lambda_ablation.svg"))
    plt.close(fig)


def main():
    sites = [
        ("Lehane 黏土", load_lehane, "kPa"),
        ("Zhang", load_zhang, "MPa"),
    ]
    results, frames = {}, []
    for tag, loader, unit in sites:
        z_raw, qc_raw, mz, my, lo, hi = loader()
        pack = analyse(tag, z_raw, qc_raw, mz, my, lo, hi, unit)
        results[tag] = pack
        frames.append(pack["metrics"])
        ls = pack["lam_star"]
        hit = "  ⚠ 撞搜索边界，无内部最优" if abs(abs(ls) - 1.3) < 1e-6 else ""
        print(f"[{tag}] 最优常数 λ* = {ls:+.2f}{hit}")
        for _, r in pack["metrics"].iterrows():
            print(f"   {r['工况']:<22s} NRMSE={r['NRMSE']:.3f}  "
                  f"R²={r['R2_trend']:.3f}  去偏RMSE={r['RMSE_debiased']:.3f}  "
                  f"MAE={r['MAE']:.3f}  Bias={r['Bias']:+.3f}")

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(paths.output(OUT_DIR, "lambda_ablation_metrics.csv"),
              index=False, encoding="utf-8-sig")
    plot_ablation(results, df)


if __name__ == "__main__":
    main()
