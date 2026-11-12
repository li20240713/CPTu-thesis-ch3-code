"""
1_method/prop_sand_yang2006.py — 砂土窗口：Yang (2006) 桩端影响区理论验证。

分支 feat/cavity-expansion-window（2026-11-09）
------------------------------------------------
本分支的本文方法改为「**理论窗口 + 统一 Boussinesq 权重**」：

    权重：w(s) = 1 − [s²/(s² + (D/2)²)]^(3/2)   （a = D/2，与土性无关）
    窗口：砂土 Yang (2006) / 黏土 Mo & Yu (2017)
    qp = α · q_c,avg，砂土 α = 0.70（NEN 9997-1，与 P.alpha_for("sand", D) 一致）；
    黏土自 2026-11-10 起改取 α_LCPC(D)，本脚本只验证砂土，不受影响。

本脚本（砂土半边）：
    1. 实现 Yang (2006) 窗口闭式（见 yang_window），其中 Δ 由 Yang 原文的
       体积应变—刚度经验关系 Δ = 50·I_r^(−1.8) 直接给出（**非独立参数**）；
    2. 对 3 个砂土场地（Zhang2020 / Amaliahaven 三桩 / Bittar2022）逐点预测
       qp 并与实测对比，输出 bias / MAPE / 窗口尺度表；
    3. 刚度 G 取 Rix & Stokoe (1991/1992) 的 CPT 相关式（无待标定参数），
       仅对整体缩放 g_scale 做敏感性；Δ 随 I_r 逐桩端自动变化，不再扫描。

Yang (2006) 公式（JGGE 132(9): 1229–1237, doi:10.1061/(ASCE)1090-0241(2006)132:9(1229)）

    η_f = 3·cosφ′ / (3 − sinφ′)
    I_r = G / (p′₀·tanφ′)
    Δ   = 50·I_r^(−1.8)                    （Yang 原文：塑性区平均体积应变，非拟合参数）
    ζ   = [ (1 + Δ) / (η_f/I_r + Δ) ]^(1/3)
        = [ (I_r^1.8 + 50) / (η_f·I_r^0.8 + 50) ]^(1/3)   ← 代入后 Δ 完全消去
    H_u = (D/2)·(ζ − 1)·tanφ′          （上方影响深度）
    H_d = (D/2)·(tanφ′ + ζ/cosφ′)      （下方影响深度）

⚠ Δ 与 I_r 共线：I_r 已含 G、p′₀、φ′，故砂窗口的入口只剩 φ′、G、p′₀ 三个量；
   G 由 CPT 相关式给定后**无自由经验参数**，旧版把 Δ 当自由参数扫描（0.001–0.05）
   属口径错误，2026-11-10 修正。

参数估算链（本脚本口径，全部显式给出、可扫描）：
    φ′   Kulhawy–Mayne 反演（qc 代替 qt；平滑 0.30 m；夹断 [25°,40°] 作护栏）
    G_max= 1634·qc^0.25·σ′v0^0.375（Rix & Stokoe 1991/1992；q_c 与 σ′v0 取 kPa）
    G    = G_SCALE·G_max = 0.30·G_max（折减为孔扩张塑性区的操作刚度，
           见 methods/prop_window.py；g_scale 扫描仅作敏感性对照）
    p′₀  = (1 + 2K₀)/3 · σ′v(z_tip)，K₀ = 0.5（正常固结砂）

⚠ φ′ / G / p′₀ 均取**桩端深度处**的值，窗口内冻结——与 master「χ 层内冻结」
同一条纪律（否则核失去平移不变性，算子非线性）。

场地应力假定
------------
    Zhang2020      γ′ = 17 kN/m³，无水位（同 3_apply/sand_zhang2020）
    Amaliahaven    γ = 18 / γ_sat = 20 kN/m³，zw = 2.0 m（场地无公开水位/重度，
                   本脚本假定；σ′v 对 φ′ 的影响为对数开根号，属次要源）
    Bittar2022     γ = 16.7 kN/m³，无水位（同 3_apply/sand_bittar2022）

产物
----
    0Data/generated/validation/yang2006_sand_metrics.csv
    （site × g_scale 的 n / bias / MAPE / H_u/D / H_d/D / ζ / I_r / Δ(派生) / φ′）

运行
----
    python 1_method/prop_sand_yang2006.py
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
from methods import prop_phi_cpt as PH
from methods.prop_window import (delta_from_ir, yang_window,
                                 g_from_cpt, G_SCALE)  # 窗口/刚度真相源

AP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "3_apply")
OUT_CSV = paths.generated("validation", "yang2006_sand_metrics.csv")
BASELINE = paths.generated("validation", "all_sites_metrics_master.csv")  # master 口径对照

# 本文 α 由 methods/prop_kernel.alpha_for 按土性+桩径给出（砂土 0.70），
# 在 evaluate() 内逐场地求值。
K0 = 0.5                     # 正常固结砂静止土压力系数（p′₀ = (1+2K₀)/3·σ′v）
SMOOTH_WIN = 0.30            # φ′ 深度窗平滑（m，同 master）
MIN_COV = 0.8                # 窗口覆盖率下限（低于则该点不计入指标）

# G = G_SCALE · G_max，G_SCALE = 0.30（G_max 折减为操作刚度，见 prop_window.py）；
# 这里扫 g_scale 作敏感性，参考档 0.30。Δ 由 I_r 派生，不扫描。
G_SCALE_SCAN = (0.15, 0.30, 0.50, 1.00)
G_SCALE_REF = G_SCALE          # 0.30
# Yang (2006) 窗口公式与 G 相关式均已下沉 methods/prop_window.py


# ------------------------------------------------------------ 工具
def _mod(alias, fname):
    """按路径加载 3_apply 下的单场地脚本（不作为包导入，复用其加载器）。"""
    spec = importlib.util.spec_from_file_location(alias, os.path.join(AP, fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


def _fine_grid(z, qc, dz):
    """排序 + 去无效值 + 线性插值到均匀细网格。"""
    z = np.asarray(z, float)
    q = np.asarray(qc, float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    o = np.argsort(z)
    z, q = z[o], q[o]
    g = np.arange(z.min(), z.max() + 1e-9, dz)
    return g, np.interp(g, z, q)


# ------------------------------------------------------------ 场地加载
def load_sites():
    """三个砂土场地：统一返回 dict(site, D, zg, qg, z_tips, obs, sv_fn)。"""
    sites = []

    # ---- Zhang (2020)：D=0.4，γ′=17 无水位 ----
    m = _mod("_y_zhang", "sand_zhang2020_cpt_pile.py")
    d = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    zq, qc = d[["depth_m_1", "qc_Mpa"]].dropna().values.T
    zm, qm = d[["depth_m_2", "qp_Mpa"]].dropna().values.T
    zg, qg = _fine_grid(zq, qc, 0.005)
    sites.append(dict(site="Zhang2020", D=float(m.D), zg=zg, qg=qg,
                      z_tips=np.asarray(zm, float), obs=np.asarray(qm, float),
                      sv_fn=lambda z, g=m.GAMMA_PRIMARY:
                          PH.sigma_v_eff(z, gamma_eff=g)))

    # ---- Amaliahaven：P02/P09/P10 三桩，桩端单点 ----
    m = _mod("_y_aa", "sand_amaliahaven_cpt_pile.py")
    det = m.load_pile_details().set_index("pile")
    for p in m.PILE_AA:
        r = det.loc[p]
        g = m.find_cpt(p)
        if g is None:
            print(f"{p}: 无桩位 CPT，跳过")
            continue
        D = float(r["D_eq"])
        fin = np.isfinite(g["depth"]) & np.isfinite(g["qc"])
        z, qc = np.asarray(g["depth"][fin]), np.asarray(g["qc"][fin])
        z_tip = float(g["z_surface"]) - float(r["pile_depth"])
        measured = float(m.tip_qp_amaliahaven(p, D))
        zg, qg = _fine_grid(z, qc, 0.01)
        sites.append(dict(site=f"Amaliahaven-{p}", D=D, zg=zg, qg=qg,
                          z_tips=np.array([z_tip]), obs=np.array([measured]),
                          sv_fn=lambda z: PH.sigma_v_eff(
                              z, gamma=18.0, gamma_sat=20.0, zw=2.0)))

    # ---- Bittar (2022)：D=0.065，γ=16.7 无水位 ----
    m = _mod("_y_bittar", "sand_bittar2022_cpt_pile.py")
    _z, _q, zg, qg, obs = m.load_bittar2022()
    zo, qo, _lab = obs[0]
    sites.append(dict(site="Bittar2022", D=float(m.D_PILE), zg=zg, qg=qg,
                      z_tips=np.asarray(zo, float), obs=np.asarray(qo, float),
                      sv_fn=m.sigma_v_eff))
    return sites


# ------------------------------------------------------------ 逐配置评估
def evaluate(sites, g_scale=G_SCALE_REF, delta_override=None):
    """一组 g_scale 下逐场地预测（Δ 由 I_r 派生），返回 (rows, pooled_obs, pooled_pred)。"""
    rows, pooled_obs, pooled_pred = [], [], []
    for s in sites:
        alpha = P.alpha_for("sand", s["D"])
        sv = s["sv_fn"](s["zg"])
        f_phi, _ = PH.phi_interpolator(s["zg"], s["qg"],
                                       smooth_window=SMOOTH_WIN, sigma_v=sv)
        preds, obs = [], []
        hu, hd, zetas, irs, phis, deltas = [], [], [], [], [], []
        for zt, ob in zip(s["z_tips"], s["obs"]):
            if not np.isfinite(ob) or ob <= 0:
                continue
            phi = f_phi(zt)
            sv_tip = float(np.interp(zt, s["zg"], sv))
            qc_tip = float(np.interp(zt, s["zg"], s["qg"])) * 1000.0   # kPa
            G = g_from_cpt(qc_tip, sv_tip, g_scale)      # Rix & Stokoe
            p0 = (1.0 + 2.0 * K0) / 3.0 * sv_tip
            H_u, H_d, zeta, ir, d = yang_window(phi, G, p0, s["D"],
                                                delta=delta_override)
            qa, cov = P.qc_avg_window(s["zg"], s["qg"], zt, s["D"], H_u, H_d)
            if cov < MIN_COV or not np.isfinite(qa):
                continue
            preds.append(alpha * qa)
            obs.append(float(ob))
            hu.append(H_u / s["D"])
            hd.append(H_d / s["D"])
            zetas.append(zeta)
            irs.append(ir)
            phis.append(phi)
            deltas.append(d)
        obs = np.asarray(obs)
        preds = np.asarray(preds)
        if obs.size:
            err = (preds - obs) / obs
            rows.append(dict(
                site=s["site"], n=int(obs.size),
                bias=float(np.mean(err) * 100.0),
                mape=float(np.mean(np.abs(err)) * 100.0),
                Hu_D=float(np.mean(hu)), Hd_D=float(np.mean(hd)),
                zeta=float(np.mean(zetas)), Ir=float(np.mean(irs)),
                delta=float(np.mean(deltas)), phi=float(np.mean(phis))))
            pooled_obs.append(obs)
            pooled_pred.append(preds)
        else:
            rows.append(dict(site=s["site"], n=0, bias=np.nan, mape=np.nan,
                             Hu_D=np.nan, Hd_D=np.nan, zeta=np.nan, Ir=np.nan,
                             delta=np.nan, phi=np.nan))
    po = np.concatenate(pooled_obs) if pooled_obs else np.array([])
    pp = np.concatenate(pooled_pred) if pooled_pred else np.array([])
    return rows, po, pp


# ------------------------------------------------------------ 主流程
def main():
    sites = load_sites()
    print(f"砂土场地 {len(sites)} 个：",
          ", ".join(f"{s['site']}(n={len(s['z_tips'])})" for s in sites))

    all_rows = []
    for gs in G_SCALE_SCAN:
        rows, po, pp = evaluate(sites, gs)
        for r in rows:
            r.update(g_scale=gs, delta_rule="50*Ir^-1.8")
        all_rows.extend(rows)
        err = (pp - po) / po if po.size else np.array([np.nan])
        print(f"[g_scale={gs:<4}] 合并 n={po.size:3d}  "
              f"bias={np.mean(err)*100:+6.1f}%  "
              f"MAPE={np.mean(np.abs(err))*100:5.1f}%  "
              f"Δ={np.nanmin([r['delta'] for r in rows]):.5f}"
              f"–{np.nanmax([r['delta'] for r in rows]):.5f}")

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("\n已保存", OUT_CSV)

    # ---- 主表：各场地随 g_scale 的 bias ----
    print("\n== 分场地 bias（%，列=g_scale） ==")
    piv = df.pivot(index="site", columns="g_scale", values="bias").round(1)
    piv["n"] = df[df.g_scale == G_SCALE_REF].set_index("site")["n"]
    print(piv.to_string())

    # ---- 窗口尺度参考（g_scale = 基准档 0.30）----
    print(f"\n== 窗口尺度与派生量（g_scale={G_SCALE_REF}） ==")
    ref = df[df.g_scale == G_SCALE_REF]
    print(ref[["site", "n", "Hu_D", "Hd_D", "zeta", "Ir", "delta", "phi"]]
          .round(4).to_string(index=False))

    # ---- master（Prandtl/χ）口径对照 ----
    try:
        base = pd.read_csv(BASELINE)
        b = base[(base.method == "proposed")
                 & (base.site.isin(["Zhang2020", "Amaliahaven", "Bittar2022"]))]
        print("\n== master 旧方案（χ 体系）砂土三场地对照 ==")
        print(b[["site", "n", "bias", "mape"]].round(1).to_string(index=False))
    except Exception as e:      # noqa: BLE001
        print("（旧方案对照表不可读：", e, "）")


if __name__ == "__main__":
    main()
