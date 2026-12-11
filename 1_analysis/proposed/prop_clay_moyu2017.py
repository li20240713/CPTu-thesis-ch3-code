"""
1_analysis/prop_clay_moyu2017.py — 黏土窗口：Mo & Yu (2017) 球形孔扩张验证。

分支 feat/cavity-expansion-window（2026-11-09）
------------------------------------------------
本分支的本文方法改为「**理论窗口 + 统一 Boussinesq 权重**」：

    权重：w(s) = 1 − [s²/(s² + (D/2)²)]^(3/2)   （a = D/2，与土性无关）
    窗口：砂土 Yang (2006) / 黏土 Mo & Yu (2017)
    qp = α · q_c,avg，黏土 α = α_LCPC(D) = 1 − 0.5·log10(D/36mm)（2026-11-10 定，
    见 methods/prop_kernel.alpha_for）；砂土/未记录土性仍为 0.70（NEN 9997-1）。

本脚本（黏土半边）：
    1. 实现 Mo & Yu (2017) CASM 不排水球形孔扩张的弹塑性边界半径 c（式 20，
       m=2 球形），按「桩端等效球形孔 + 上下对称」假设给窗口 H = c − D/2；
    2. G₀ 由 CASM 弹性关系给出，不再经 s_u（2026-11-10 口径）；
    3. 对 3 个黏土场地（Lehane1994 / Kou2018 / Lehane2003）逐点预测 qp 并与
       实测对比，输出 bias / MAPE / 窗口尺度表；
    4. 以 R₀ = 1.01 近似正常固结土（数值正则化），扫描 R₀ 的 NC 近邻敏感性
       与 κ（e–ln p′ 回弹指数）。

Mo & Yu (2017) 公式（Géotechnique 67(6): 503–515, doi:10.1680/jgeot.15.P.261）

    a = D/2（桩端等效球形孔半径），a₀ = 0 → T = a³（「桩贯入前无孔」）
    A = (lnR₀ / ln r*)^(1/n) · M·p′₀ / (2G₀)
    c = a · [1 − exp(−A)]^(−1/3)          （弹塑性边界半径）
    H_u = H_d = c − D/2                    （上下对称：本文几何等效假设）

G₀ 的 CASM 弹性关系（2026-11-10 起，不再用 G₀ = kg·s_u）：

    G₀ = (1+m)(1−2μ)·v·p′₀ / {2[1+(m−1)μ]·κ},   m = 2（球形孔）
       = 3(1−2μ)·v·p′₀ / [2(1+μ)·κ]

    μ = （有效应力）泊松比；v = 1+e 比容（原式记作 ν，为避免与泊松比混淆改记 v）；
    κ = e–ln p′ 回弹指数；p′₀ = (1+2K₀)/3·σ′v(z_tip)，K₀ = 0.5。

⚠ 关键结构性后果：G₀ ∝ p′₀ ⇒ A = (lnR₀/ln r*)^(1/n)·M(1+μ)κ / [3(1−2μ)v]
    中 p′₀ 完全消去 ⇒ c/a 与深度、应力、q_c 均无关，黏土窗口是常数倍 D
    （演示值 μ=0.3、v=2.0、κ=0.05、R₀=1.01 时 H ≈ 2.68D）。窗口不再随桩端土刚度漂移，
    Kou2018 夹层剖面的失控窗口随之消失；代价是黏土侧的「自适应」只剩场地级常数。

⚠ 模型假设（均非 Mo & Yu 原文结论）：
    a. 「桩端 ≈ 球形孔扩张」是几何等效假设，需数值/试验进一步验证；
    b. 「c − a 同时用于上下两侧」是对称假设（实际贯入上侧有桩身遮挡）；
    c. 严格正常固结 R₀ = 1 时 lnR₀ = 0 ⇒ A = 0 ⇒ c → ∞（解析奇异）。本文取
       R₀ = 1.01 作为「近正常固结」的数值正则化近似，它不同于严格 NC 解析解，
       也不能据此宣称理论发散问题已解决；c/D 对该取值高度敏感（见主扫描），
       影响范围的工程合理性须结合 3.3 敏感性分析交代。

参数口径（μ、v、κ 为 2026-11-10 参数讨论未决项，脚本取文献典型值作演示）：
    M=1.2（φ_cs=30° 临界状态应力比）、r*=2、n=2（CASM 典型值）
    μ=0.30、v=2.00、κ=0.05（演示；κ 扫描 0.02/0.05/0.10）
    R₀ = 1.01（基准，近似正常固结）；主扫描 1.00001–2.0（NC 近邻敏感性）
    p′₀ 由各场地 σ′v 剖面给出
    ⚠ 旧链路 su=(qc−σv0)/Nk、G₀=kg·su 已整体删除（N_k、kg 不再进入窗口）。

场地应力口径
------------
    Lehane1994   γ = 18.5 kN/m³、zw = 1.0 m（**本脚本假定**：源数据无重度/水位；
                 Kinnegar 软黏土典型值）
    Kou2018      分层重度 + 水位取地面（复用 3_apply 脚本的 sigma_v_eff）
    Lehane2003   γ = 17 kN/m³、zw = 1.9 m（同 3_apply 脚本）

产物
----
    6_result/MoYu2017/moyu2017_clay_metrics.csv
    （site × scan(R0/kappa) × (r0, kappa) 的 n / bias / MAPE / H_D / c_over_a / G0 / p0）

运行
----
    python 1_analysis/prop_clay_moyu2017.py
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import paths
from methods import prop_kernel as P
from methods.m02_proposed.prop_window import g0_from_casm, moyu_window  # 窗口真相源

AP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "3_apply")
OUT_CSV = paths.result("MoYu2017", "moyu2017_clay_metrics.csv")
BASELINE = paths.result("all_sites", "all_sites_metrics_master.csv")  # master 口径对照

# 本文 α 由 methods/prop_kernel.alpha_for 按土性+桩径给出（黏土 α_LCPC(D)），
# 在 evaluate() 内逐场地求值；不再用全局常数 0.70。
K0 = 0.5                     # p′₀ = (1+2K₀)/3·σ′v（与砂土脚本同口径）
MIN_COV = 0.8                # 窗口覆盖率下限

# ---- CASM / 孔扩张参数 ----
M_CSL = 1.2                  # 临界状态应力比（φ_cs = 30°）
R_STAR = 2.0                 # CASM 参数 r*
N_CASM = 2.0                 # CASM 参数 n
M_CAVITY = 2.0               # m = 2：球形孔扩张（Mo & Yu 2017 式 20）
A0 = 0.0                     # 初始等效孔半径（T = a³）

# ---- CASM 弹性常数（G₀ 入口；取值为 2026-11-10 参数讨论未决项，此处为演示典型值）----
MU_POISSON = 0.30            # μ：（有效应力）泊松比
V_SPECIFIC = 2.00            # v = 1+e：比容（原式记 ν）
KAPPA_SW = 0.05              # κ：e–ln p′ 回弹指数

R0_SCAN = (1.00001, 1.0001, 1.001, 1.01, 1.05, 1.2, 1.5, 2.0)  # 主扫描：R₀（κ 固定 0.05）
KAPPA_SCAN = (0.02, 0.05, 0.10)             # 副扫描：κ（R₀ 固定 R0_REF）
R0_REF = 1.01                                # 基准：近正常固结的数值正则化取值


# G₀ 与弹塑性边界公式已下沉 methods/m02_proposed/prop_window.py（本脚本只保留扫描与评估）。
# 注意：所有调用均显式传 r0 / mu / v / kappa，避免依赖模块默认值。


# ------------------------------------------------------------ 工具
def _mod(alias, fname):
    """按路径加载 3_apply 下的单场地脚本（不作为包导入，复用其加载器）。"""
    spec = importlib.util.spec_from_file_location(alias, os.path.join(AP, fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------ 场地加载
def load_sites():
    """三个黏土场地：统一返回 dict(site, D, zg, qg, z_tips, obs, sv_eff, sv_tot)。

    sv_eff : 有效上覆应力（kPa），callable(z)；窗口链只用这一项。
    sv_tot : 总上覆应力（kPa），callable(z)；旧 su 链路遗留，当前窗口不再使用。
    """
    sites = []

    # ---- Lehane (1994)：D=0.102，γ=18.5、zw=1.0（本脚本假定）----
    m = _mod("_m_lehane1994", "clay_lehane1994_cpt_pile.py")
    zg, qc_i, zm, qm = m.load_lehane()
    sites.append(dict(
        site="Lehane1994", D=float(m.D_LEHANE), zg=zg, qg=qc_i,
        z_tips=np.asarray(zm, float), obs=np.asarray(qm, float),
        sv_eff=lambda z: PH_sigma(z, gamma=18.5, gamma_sat=18.5, zw=1.0),
        sv_tot=lambda z: 18.5 * np.asarray(z, float)))

    # ---- Kou (2018)：D=0.40，分层重度 + 水位取地面（源 .m 口径）----
    m = _mod("_m_kou", "clay_kou2018_cpt_pile.py")
    _z, _q, zg, qg, obs = m.load_kou2018()
    zo = np.concatenate([o[0] for o in obs])
    qo = np.concatenate([o[1] for o in obs])
    sites.append(dict(
        site="Kou2018", D=float(m.D_PILE), zg=zg, qg=qg,
        z_tips=np.asarray(zo, float), obs=np.asarray(qo, float),
        sv_eff=m.sigma_v_eff,
        sv_tot=lambda z, f=m.sigma_v_eff: f(z) + 9.81 * np.asarray(z, float)))

    # ---- Lehane (2003)：D_eq=0.395，γ=17、zw=1.9（源 .m 口径）----
    m = _mod("_m_lehane2003", "clay_lehane2003_cpt_pile.py")
    _z, _q, zg, qg, obs = m.load_lehane2003()
    zo, qo, _lab = obs[0]
    sites.append(dict(
        site="Lehane2003", D=float(m.D_PILE), zg=zg, qg=qg,
        z_tips=np.asarray(zo, float), obs=np.asarray(qo, float),
        sv_eff=m.sigma_v_eff,
        sv_tot=lambda z, g=m.GAMMA, w=m.WATER_TABLE:
            g * np.asarray(z, float)))

    return sites


def PH_sigma(z, gamma, gamma_sat, zw):
    """σ′ᵥ（kPa）：天然重度 + 水位口径（复刻 prop_phi_cpt.sigma_v_eff）。"""
    z = np.asarray(z, float)
    sig_v = np.where(z <= zw, gamma * z, gamma * zw + gamma_sat * (z - zw))
    u = np.where(z <= zw, 0.0, 9.81 * (z - zw))
    return np.clip(sig_v - u, 1.0, None)


# ------------------------------------------------------------ 逐配置评估
def evaluate(sites, r0, kappa, mu=MU_POISSON, v=V_SPECIFIC):
    """一组 (R₀, κ) 下逐场地预测，返回 (rows, pooled_obs, pooled_pred)。"""
    rows, pooled_obs, pooled_pred = [], [], []
    for s in sites:
        alpha = P.alpha_for("clay", s["D"])
        preds, obs = [], []
        hs, cs, g0s, p0s = [], [], [], []
        for zt, ob in zip(s["z_tips"], s["obs"]):
            if not np.isfinite(ob) or ob <= 0:
                continue
            sv = float(np.interp(zt, s["zg"], s["sv_eff"](s["zg"])))
            p0 = (1.0 + 2.0 * K0) / 3.0 * sv
            G0 = g0_from_casm(p0, mu=mu, v=v, kappa=kappa)
            H_u, H_d, c_a = moyu_window(s["D"], p0, G0, r0=r0)
            if not np.isfinite(H_u):
                continue
            qa, cov = P.qc_avg_window(s["zg"], s["qg"], zt, s["D"], H_u, H_d)
            if cov < MIN_COV or not np.isfinite(qa):
                continue
            preds.append(alpha * qa)
            obs.append(float(ob))
            hs.append(H_u / s["D"])
            cs.append(c_a)
            g0s.append(G0)
            p0s.append(p0)
        obs = np.asarray(obs)
        preds = np.asarray(preds)
        if obs.size:
            err = (preds - obs) / obs
            rows.append(dict(
                site=s["site"], n=int(obs.size),
                bias=float(np.mean(err) * 100.0),
                mape=float(np.mean(np.abs(err)) * 100.0),
                H_D=float(np.mean(hs)), c_over_a=float(np.mean(cs)),
                G0_kPa=float(np.mean(g0s)), p0_kPa=float(np.mean(p0s))))
            pooled_obs.append(obs)
            pooled_pred.append(preds)
        else:
            rows.append(dict(site=s["site"], n=0, bias=np.nan, mape=np.nan,
                             H_D=np.nan, c_over_a=np.nan,
                             G0_kPa=np.nan, p0_kPa=np.nan))
    po = np.concatenate(pooled_obs) if pooled_obs else np.array([])
    pp = np.concatenate(pooled_pred) if pooled_pred else np.array([])
    return rows, po, pp


# ------------------------------------------------------------ 主流程
def main():
    sites = load_sites()
    print(f"黏土场地 {len(sites)} 个：",
          ", ".join(f"{s['site']}(n={len(s['z_tips'])})" for s in sites))
    print(f"G₀ 口径：CASM 弹性式（m=2），μ={MU_POISSON} v={V_SPECIFIC} κ={KAPPA_SW}")
    print(f"R₀ 基准：{R0_REF}（近正常固结数值正则化；严格 R₀=1 时 c 发散）")
    print("α 口径：" + ", ".join(
        f"{s['site']}={P.alpha_for('clay', s['D']):.4f}" for s in sites)
        + "（LCPC α(D)=1−0.5·log10(D/36mm)）")

    all_rows = []
    print("\n== 主扫描：R₀（κ=0.05） ==")
    for r0 in R0_SCAN:
        rows, po, pp = evaluate(sites, r0, KAPPA_SW)
        for r in rows:
            r.update(r0=r0, kappa=KAPPA_SW, scan="R0")
        all_rows.extend(rows)
        err = (pp - po) / po if po.size else np.array([np.nan])
        hd = np.nanmean([r["H_D"] for r in rows])
        print(f"[R₀={r0:<8}] 合并 n={po.size:3d}  bias={np.mean(err)*100:+6.1f}%  "
              f"MAPE={np.mean(np.abs(err))*100:5.1f}%  H/D={hd:.2f}")

    print(f"\n== 副扫描：κ（R₀={R0_REF}） ==")
    for kap in KAPPA_SCAN:
        rows, po, pp = evaluate(sites, R0_REF, kap)
        for r in rows:
            r.update(r0=R0_REF, kappa=kap, scan="kappa")
        all_rows.extend(rows)
        err = (pp - po) / po if po.size else np.array([np.nan])
        print(f"[κ={kap:<6}] 合并 n={po.size:3d}  bias={np.mean(err)*100:+6.1f}%  "
              f"MAPE={np.mean(np.abs(err))*100:5.1f}%")

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("\n已保存", OUT_CSV)

    # ---- 分场地表（主扫描）----
    sub = df[df.scan == "R0"]
    print("\n== 分场地 bias（%，κ=0.05，列=R₀） ==")
    piv = sub.pivot(index="site", columns="r0", values="bias").round(1)
    piv["n"] = sub[np.isclose(sub.r0, R0_REF)].set_index("site")["n"]
    print(piv.to_string())

    print("\n== 窗口尺度 H/D（κ=0.05，列=R₀） ==")
    piv2 = sub.pivot(index="site", columns="r0", values="H_D").round(2)
    print(piv2.to_string())

    # ---- 代数核对：A 与 p′₀ 无关 ----
    print("\n== 核对：A 与 p′₀ 无关 ⇒ H/D 恒定 ==")
    for p0 in (50.0, 113.0, 300.0):
        G0 = g0_from_casm(p0)
        H_u, _, c_a = moyu_window(1.0, p0, G0, r0=R0_REF)
        print(f"p′₀={p0:6.1f} kPa  G₀={G0:8.1f} kPa  c/a={c_a:.4f}  H/D={H_u:.4f}")

    # ---- master（Prandtl/χ）口径对照 ----
    try:
        base = pd.read_csv(BASELINE)
        b = base[(base.method == "proposed")
                 & (base.site.isin(["Lehane1994", "Kou2018", "Lehane2003"]))]
        print("\n== master 旧方案（χ 体系）黏土三场地对照 ==")
        print(b[["site", "n", "bias", "mape"]].round(1).to_string(index=False))
    except Exception as e:      # noqa: BLE001
        print("（旧方案对照表不可读：", e, "）")


if __name__ == "__main__":
    main()
