"""
1_method/prop_clay_moyu2017.py — 黏土窗口：Mo & Yu (2017) 球形孔扩张验证。

分支 feat/cavity-expansion-window（2026-11-09）
------------------------------------------------
本分支的本文方法改为「**理论窗口 + 统一 Boussinesq 权重**」：

    权重：w(s) = 1 − [s²/(s² + (D/2)²)]^(3/2)   （a = D/2，与土性无关）
    窗口：砂土 Yang (2006) / 黏土 Mo & Yu (2017)
    qp = α · q_c,avg，α = 0.70（NEN 9997-1，同 master 口径）

本脚本（黏土半边）：
    1. 实现 Mo & Yu (2017) CASM 不排水球形孔扩张的弹塑性边界半径 c（式 20，
       m=2 球形），按「桩端等效球形孔 + 上下对称」假设给窗口 H = c − D/2；
    2. 对 3 个黏土场地（Lehane1994 / Kou2018 / Lehane2003）逐点预测 qp 并与
       实测对比，输出 bias / MAPE / 窗口尺度表；
    3. 扫描两个最敏感入口：R₀（初始超固结比，NC 附近 c 发散）与 kg（G₀/su 比）。

Mo & Yu (2017) 公式（Géotechnique 67(6): 503–515, doi:10.1680/jgeot.15.P.261）

    a = D/2（桩端等效球形孔半径），a₀ = 0 → T = a³（「桩贯入前无孔」）
    A = (lnR₀ / ln r*)^(1/n) · M·p′₀ / (2G₀)
    c = a · [1 − exp(−A)]^(−1/3)          （弹塑性边界半径）
    H_u = H_d = c − D/2                    （上下对称：本文几何等效假设）

⚠ 两点必须交代的模型假设（均非 Mo & Yu 原文结论）：
    a. 「桩端 ≈ 球形孔扩张」是几何等效假设，需数值/试验进一步验证；
    b. 「c − a 同时用于上下两侧」是对称假设（实际贯入上侧有桩身遮挡）。
    c. R₀ → 1 时 c → ∞（NC 发散）：R₀ = 1.00001 只是数值正则化，本脚本
       将其作为敏感性扫描的端点而非推荐取值。

参数估算链（本脚本口径，全部显式给出、可扫描）：
    R₀   初始超固结比（p′_y0/p′₀），扫描 1.00001–2.0（黏土路线的生死线）
    M=1.2（φ_cs=30° 的临界状态应力比）、r*=2、n=2（CASM 典型值）
    G₀  = kg · su，kg 扫描（典型 100–400）
    su  = (qc − σv0)/Nk，Nk = 15（无孔压数据，qc 代替 qt 的已知限制）
    p′₀ = (1 + 2K₀)/3 · σ′v(z_tip)，K₀ = 0.5（与砂土脚本同口径）

场地应力口径
------------
    Lehane1994   γ = 18.5 kN/m³、zw = 1.0 m（**本脚本假定**：源数据无重度/水位；
                 Kinnegar 软黏土典型值）
    Kou2018      分层重度 + 水位取地面（复用 3_apply 脚本的 sigma_v_eff）
    Lehane2003   γ = 17 kN/m³、zw = 1.9 m（同 3_apply 脚本）

产物
----
    0Data/generated/validation/moyu2017_clay_metrics.csv

运行
----
    python 1_method/prop_clay_moyu2017.py
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import prop_kernel as P

AP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "3_apply")
OUT_CSV = paths.generated("validation", "moyu2017_clay_metrics.csv")
BASELINE = paths.generated("validation", "all_sites_metrics.csv")  # master 口径对照

ALPHA = P.ALPHA_NEN          # 0.70
K0 = 0.5                     # p′₀ = (1+2K₀)/3·σ′v（与砂土脚本同口径）
SMOOTH_WIN = None            # 黏土不走 φ′，无平滑需求
MIN_COV = 0.8                # 窗口覆盖率下限

# ---- CASM / 不排水强度参数（典型值，见 docstring）----
M_CSL = 1.2                  # 临界状态应力比（φ_cs = 30°）
R_STAR = 2.0                 # CASM 参数 r*
N_CASM = 2.0                 # CASM 参数 n
NK = 15.0                    # 圆锥系数（su = (qc − σv0)/Nk）
A0 = 0.0                     # 初始等效孔半径（T = a³）

R0_SCAN = (1.00001, 1.05, 1.2, 1.5, 2.0)   # 主扫描：R₀
KG_SCAN = (100.0, 200.0, 400.0)            # 副扫描：G₀/su（固定 R₀=1.2）
R0_FOR_KG = 1.2


# ------------------------------------------------------------ Mo & Yu (2017)
def moyu_window(D, p0_kpa, G0_kpa, r0=R0_FOR_KG, M=M_CSL, r_star=R_STAR,
                n=N_CASM, a0=A0):
    """弹塑性边界窗口，返回 (H_u, H_d, c_over_a)。

    D      : 桩径（m）
    p0_kpa : 初始平均有效应力（kPa）
    G0_kpa : 初始剪切模量（kPa）
    r0     : 初始超固结比 R₀ = p′_y0/p′₀
    """
    a = 0.5 * float(D)
    arg = (np.log(float(r0)) / np.log(float(r_star))) ** (1.0 / float(n))
    expo = arg * float(M) * float(p0_kpa) / (2.0 * float(G0_kpa))
    denom = 1.0 - np.exp(-expo)
    if denom <= 1e-12:
        return np.nan, np.nan, np.inf
    T = a ** 3 - float(a0) ** 3
    c = (T / denom) ** (1.0 / 3.0)
    H = float(c) - a
    return H, H, float(c) / a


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

    sv_eff / sv_tot : 有效 / 总上覆应力（kPa），均为 callable(z)。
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
def evaluate(sites, r0, kg):
    """一组 (R₀, kg) 下逐场地预测，返回 (rows, pooled_obs, pooled_pred)。"""
    rows, pooled_obs, pooled_pred = [], [], []
    for s in sites:
        preds, obs = [], []
        hs, cs = [], []
        for zt, ob in zip(s["z_tips"], s["obs"]):
            if not np.isfinite(ob) or ob <= 0:
                continue
            sv = float(np.interp(zt, s["zg"], s["sv_eff"](s["zg"])))
            sv0 = float(np.interp(zt, s["zg"], s["sv_tot"](s["zg"])))
            qc_tip = float(np.interp(zt, s["zg"], s["qg"])) * 1000.0   # kPa
            su = max(qc_tip - sv0, 1.0) / NK
            G0 = kg * su
            p0 = (1.0 + 2.0 * K0) / 3.0 * sv
            H_u, H_d, c_a = moyu_window(s["D"], p0, G0, r0=r0)
            if not np.isfinite(H_u):
                continue
            qa, cov = P.qc_avg_window(s["zg"], s["qg"], zt, s["D"], H_u, H_d)
            if cov < MIN_COV or not np.isfinite(qa):
                continue
            preds.append(ALPHA * qa)
            obs.append(float(ob))
            hs.append(H_u / s["D"])
            cs.append(c_a)
        obs = np.asarray(obs)
        preds = np.asarray(preds)
        if obs.size:
            err = (preds - obs) / obs
            rows.append(dict(
                site=s["site"], n=int(obs.size),
                bias=float(np.mean(err) * 100.0),
                mape=float(np.mean(np.abs(err)) * 100.0),
                H_D=float(np.mean(hs)), c_over_a=float(np.mean(cs))))
            pooled_obs.append(obs)
            pooled_pred.append(preds)
        else:
            rows.append(dict(site=s["site"], n=0, bias=np.nan, mape=np.nan,
                             H_D=np.nan, c_over_a=np.nan))
    po = np.concatenate(pooled_obs) if pooled_obs else np.array([])
    pp = np.concatenate(pooled_pred) if pooled_pred else np.array([])
    return rows, po, pp


# ------------------------------------------------------------ 主流程
def main():
    sites = load_sites()
    print(f"黏土场地 {len(sites)} 个：",
          ", ".join(f"{s['site']}(n={len(s['z_tips'])})" for s in sites))

    all_rows = []
    print("\n== 主扫描：R₀（kg=200） ==")
    for r0 in R0_SCAN:
        rows, po, pp = evaluate(sites, r0, 200.0)
        for r in rows:
            r.update(r0=r0, kg=200.0, scan="R0")
        all_rows.extend(rows)
        err = (pp - po) / po if po.size else np.array([np.nan])
        print(f"[R₀={r0:<8}] 合并 n={po.size:3d}  bias={np.mean(err)*100:+6.1f}%  "
              f"MAPE={np.mean(np.abs(err))*100:5.1f}%")

    print("\n== 副扫描：kg（R₀=1.2） ==")
    for kg in KG_SCAN:
        rows, po, pp = evaluate(sites, R0_FOR_KG, kg)
        for r in rows:
            r.update(r0=R0_FOR_KG, kg=kg, scan="kg")
        all_rows.extend(rows)
        err = (pp - po) / po if po.size else np.array([np.nan])
        print(f"[kg={kg:<6}] 合并 n={po.size:3d}  bias={np.mean(err)*100:+6.1f}%  "
              f"MAPE={np.mean(np.abs(err))*100:5.1f}%")

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("\n已保存", OUT_CSV)

    # ---- 分场地表（主扫描）----
    print("\n== 分场地 bias（%，kg=200，列=R₀） ==")
    sub = df[(df.scan == "R0") & np.isclose(df.kg, 200.0)]
    piv = sub.pivot(index="site", columns="r0", values="bias").round(1)
    piv["n"] = sub[np.isclose(sub.r0, R0_FOR_KG)].set_index("site")["n"]
    print(piv.to_string())

    print("\n== 窗口尺度 H/D（kg=200，列=R₀） ==")
    piv2 = sub.pivot(index="site", columns="r0", values="H_D").round(2)
    print(piv2.to_string())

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
