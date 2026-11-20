"""
3_apply/all_sites_export.py — 全数据集逐点配对导出（原 all_sites_cpt_pile.py 的
「取点 → 配对 → CSV」段；图件部分已被 site_metrics_summary.py 取代，
原脚本 2026-11-18 归档至 .workbuddy/trash_20261118_allsites/）。

职责
----
    复用各单场地脚本的加载与曲线函数（`load_*` / `curves_all` / `method_curves`），
    逐场地取点 → 六方法配对 → 落两份 CSV：

    all_sites_metrics.csv   场地 × 方法的 n / bias% / MAPE% / R²
    all_sites_points.csv    逐点配对（site, soil, pile, obs, 六方法预测）；
                            pile 列：Duffy2024 = P02/P09/P10，
                            Zhang2020 = P3，其余场地为空

    这两份 CSV 是 site_metrics_summary.py（Fig_all_sites_method_metrics
    九宫格 / Fig_soil_group_summary 分组图）的唯一数据源。

口径（与原脚本一致，未改动）
----
    - 六方法折减系数：Koppejan 0.70 / LCPC 1−0.5·log10(D/36 mm) /
      de Boorder 0.74 / De Beer 不乘 α / T&L2025 0.70 /
      本文：黏土 α(D) = 1−0.5·log10(D/36mm)（ICP-05/LCPC），砂土 0.70（NEN）；
      由 methods/prop_kernel.alpha_for 统一给出。
    - Zhang2020 土性更正（2026-11-12）：黏土口径，验证取 P3
      （P2 约 1.9 倍偏高剔除、P1 采样减半）。
    - T&L2025 土性 = 砂土（2026-11-16/18 确认，产地 Forrestdale），
      土性组别仍记 other（不进汇总图）。
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import paths
from methods import prop_window as W
from methods import koppejan as K, lcpc as L
from methods import de_border as B, de_beer as DB
from methods.utils import predict_qp as scan_cone

AP = os.path.join(ROOT, "3_apply")
OUT_CSV = paths.generated("validation", "all_sites_metrics.csv")
OUT_PTS = paths.generated("validation", "all_sites_points.csv")

ALPHA_KOPPEJAN = 0.70
ALPHA_DEBORDER = 0.74
ALPHA_TL2025 = 0.70

# 六方法（取点/出表用全 6 方法；key 与单场地脚本一致）
METHODS = [
    ("proposed",  "本文方法",                "#163A5F"),
    ("koppejan",  r"$\mathrm{Koppejan}$",    "#3977A8"),
    ("lcpc",      r"$\mathrm{LCPC}$",        "#159A9C"),
    ("de_border", r"$\mathrm{de\,Boorder}$", "#8174B5"),
    ("de_beer",   r"$\mathrm{De\,Beer}$",    "#7295B5"),
    ("tl2025",    r"$\mathrm{T&L2025}$",     "#526D82"),
]
KEYS = [m[0] for m in METHODS]

# 场地顺序与土性组别（Zhang2020 粉土按黏土口径；T&L2025 记 other 不进汇总图）
SITE_ORDER = ["Zhang2020", "Duffy2024", "Bittar2022",
              "Lehane1994", "Kou2018", "Lehane2003", "T&L2025"]
SITE_SOIL = {"Zhang2020": "clay", "Duffy2024": "sand", "Bittar2022": "sand",
             "Lehane1994": "clay", "Kou2018": "clay", "Lehane2003": "clay",
             "T&L2025": "other"}


def alpha_icp(D):
    """ICP-05 桩端折减系数。"""
    return 1.0 - 0.5 * np.log10(D / 0.036)


def _mod(alias, fname):
    """按路径加载 3_apply 下的单场地脚本（不作为包导入）。"""
    spec = importlib.util.spec_from_file_location(
        alias, os.path.join(AP, fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------ 逐场地取点
def site_zhang2020():
    """Zhang (2020) 东营粉土场地：黏土口径（Mo&Yu 窗口 + α_LCPC(D)），P3 记录。

    三组贯入记录中验证只取 P3（172 点，点最多、深度覆盖最全）：
    P2 整体约为 P1/P3 的 1.9 倍（疑桩型/标定不同）而剔除，P1 与 P3 一致
    但采样密度仅一半。剔除理由与逐桩数据见 clay_zhang2020_cpt_pile.py。
    """
    m = _mod("_s_zhang2020", "clay_zhang2020_cpt_pile.py")
    zq, qc, zm, qm = m.load_p3()
    D = m.D
    zr = (float(zm.min()), float(zm.max()))
    zs, qp = W.proposed_curves(zq, qc, D, "clay", W.sigma_v_default,
                               step=m.STEP)

    pred = {"proposed": np.interp(zm, zs, qp, left=np.nan, right=np.nan)}
    zz_k, qa_k = K.koppejan_profile(zq, qc, D, z_range=zr)
    pred["koppejan"] = ALPHA_KOPPEJAN * np.interp(zm, zz_k, qa_k)
    zz_l, qa_l = L.lcpc_profile(zq, qc, D, z_range=zr)
    pred["lcpc"] = alpha_icp(D) * np.interp(zm, zz_l, qa_l)
    zz_b, qa_b = B.de_border_profile(zq, qc, D, z_range=zr)
    pred["de_border"] = ALPHA_DEBORDER * np.interp(zm, zz_b, qa_b)
    # De Beer 的 σ′v 与 Step 2 重度均按 Zhang2020 场地口径（γ′ = 17 kN/m³）
    zz_db, qb_db = DB.de_beer_profile(zq, qc, D, z_range=zr,
                                      sigma_v_eff=W.sigma_v_default(zq),
                                      gamma_step2=17.0)
    pred["de_beer"] = np.interp(zm, zz_db, qb_db)
    zz_t, qa_t = scan_cone(qc, zq, D, "tl2018", z_range=zr)
    pred["tl2025"] = ALPHA_TL2025 * np.interp(zm, zz_t, qa_t)
    return dict(site="Zhang2020", obs=np.asarray(qm, float), pred=pred,
                piles=[m.PILE] * len(zm))


def site_duffy2024():
    """Duffy et al. (2024) 极密实砂三桩：桩端单点（实测由光纤轴力折算）。"""
    m = _mod("_s_duffy2024", "sand_duffy2024_cpt_pile.py")
    recs = m.load_duffy2024()
    obs = np.array([r["measured"] for r in recs], float)
    pred = {k: np.array([r["preds"][k] for r in recs], float) for k in KEYS}
    return dict(site="Duffy2024", obs=obs, pred=pred,
                piles=[r["pile"] for r in recs])


def _site_curve_module(alias, fname, site, loader):
    """Bittar2022 / Kou2018 / Lehane2003 共用：curves_all 六方法 + 逐点配对。

    兼容两种返回签名：dict（Bittar2022 / Lehane2003）与
    (dict, f_chi)（Kou2018）——旧版 (curves, f_chi[, phi_info]) 元组口径已废。
    """
    m = _mod(alias, fname)
    _, _, zg, qg, obs = getattr(m, loader)()
    sv = m.sigma_v_eff(zg)
    out = m.curves_all(zg, qg, sv)
    if isinstance(out, tuple):
        out = out[0]
    curves = out                     # {key: (z, qp)}
    oz = np.concatenate([o[0] for o in obs])
    oq = np.concatenate([o[1] for o in obs])
    pred = {k: np.interp(oz, curves[k][0], curves[k][1],
                         left=np.nan, right=np.nan) for k in KEYS}
    return dict(site=site, obs=oq, pred=pred)


def site_lehane1994():
    """Lehane (1994) 黏土：qc 0.005 m 网格 + 实测 qb 剖面。"""
    m = _mod("_s_lehane1994", "clay_lehane1994_cpt_pile.py")
    z, qc, zm, qm = m.load_lehane()
    zr = (float(zm.min()), float(zm.max()))
    curves = m.method_curves(z, qc, m.D_LEHANE, zr)
    pred = {k: np.interp(zm, zz, qp) for k, zz, qp in curves}
    return dict(site="Lehane1994", obs=np.asarray(qm, float), pred=pred)


def site_tl2025():
    """T&L2025 砂土（Forrestdale）：65 / 100 mm 双桩径合并（演示用，不作定量依据）。"""
    m = _mod("_s_tl2025", "other_tl2025_cpt_pile.py")
    cases = m.load_tl2025()
    obs_all, pred_all = [], {k: [] for k in KEYS}
    for _tag, z, qc, zm, qm, D in cases:
        curves = m.method_curves(z, qc, D)
        msk = (zm >= m.Z_RANGE[0]) & (zm <= m.Z_RANGE[1])   # 与单场地图同口径
        obs_all.append(np.asarray(qm[msk], float))
        for k, zz, qp in curves:
            pred_all[k].append(np.interp(zm[msk], zz, qp))
    return dict(site="T&L2025",
                obs=np.concatenate(obs_all),
                pred={k: np.concatenate(v) for k, v in pred_all.items()})


def collect():
    recs = [
        site_zhang2020(),
        site_duffy2024(),
        _site_curve_module("_s_bittar2022", "sand_bittar2022_cpt_pile.py",
                           "Bittar2022", "load_bittar2022"),
        site_lehane1994(),
        _site_curve_module("_s_kou2018", "clay_kou2018_cpt_pile.py", "Kou2018",
                           "load_kou2018"),
        _site_curve_module("_s_lehane2003", "clay_lehane2003_cpt_pile.py",
                           "Lehane2003", "load_lehane2003"),
        site_tl2025(),
    ]
    return recs


# ------------------------------------------------------------ 统计
def stats(obs, pred):
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    m = np.isfinite(obs) & np.isfinite(pred) & (obs > 0)
    if m.sum() < 2:
        return dict(n=int(m.sum()), bias=np.nan, mape=np.nan, r2=np.nan)
    e = pred[m] - obs[m]
    ss = float(np.sum((obs[m] - obs[m].mean()) ** 2))
    return dict(n=int(m.sum()),
                bias=float(np.mean(e / obs[m]) * 100.0),
                mape=float(np.mean(np.abs(e / obs[m])) * 100.0),
                r2=float(1.0 - np.sum(e ** 2) / ss) if ss > 0 else np.nan)


def main():
    os.makedirs(paths.generated("validation"), exist_ok=True)
    recs = collect()

    tab = []
    print("== 逐场地样本数 ==")
    for r in recs:
        n = stats(r["obs"], r["pred"]["proposed"])["n"]
        print(f"  {r['site']:<14s} {SITE_SOIL[r['site']]:<5s} n={n}")
        for key, lab, _col in METHODS:
            s = stats(r["obs"], r["pred"][key])
            tab.append(dict(site=r["site"], soil=SITE_SOIL[r["site"]],
                            method=key, n=s["n"], bias=s["bias"],
                            mape=s["mape"], r2=s["r2"]))
    tab = pd.DataFrame(tab)
    tab.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("已保存", OUT_CSV)

    pts = []
    for r in recs:
        piles = r.get("piles") or [""] * len(np.asarray(r["obs"], float))
        for i, o in enumerate(np.asarray(r["obs"], float)):
            row = dict(site=r["site"], soil=SITE_SOIL[r["site"]],
                       pile=piles[i], obs_qp=o)
            for key, *_ in METHODS:
                row["pred_" + key] = float(np.asarray(r["pred"][key])[i])
            pts.append(row)
    pts = pd.DataFrame(pts)
    pts.to_csv(OUT_PTS, index=False, encoding="utf-8-sig")
    print("已保存", OUT_PTS)

    print("== 分场地偏差（%）==")
    pv = tab.pivot(index="site", columns="method", values="bias")
    print(pv.reindex(SITE_ORDER)[KEYS].round(1).to_string())


if __name__ == "__main__":
    main()
