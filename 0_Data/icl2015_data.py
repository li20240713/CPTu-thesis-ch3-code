# -*- coding: utf-8 -*-
"""
0_Data/icl2015_data.py — ICL 砂土桩数据库（0_Data/ICL_sand_2015/）加载层。

数据
----
    三个 CSV（用户提供，2026-11-12 入库）：
      icl_site_info_s2.csv  场地信息（sheet / 水位 / 土性 / 国家）
      icl_pile_index_s2.csv 桩信息（桩型 / 桩长 / 桩径 / qm·qs·qb / flag）
      icl_cpt_data_s2.csv   CPT 剖面（sheet / sounding / depth_m / qc_MPa）
    57 个场地、105 根桩、每场地 1–2 个 CPT 孔。qb 质量分三档：
      NOTE;…;NOTE       静载试验实测（qm − qs）
      QS_EST;QB_EST     数据库按 qs:qb = 6:4 拆分的估算值（非实测）
      QB_DERIVED        抗拔桩（qb = 0，无端阻实测）

口径（2026-11-12 定，供 qp 预测验证）
----
    1. 只取**闭口 / 实心桩**（方桩 / 圆闭口钢管 / 闭口混凝土 / 八角桩）：
       开口桩桩端面积含 plugging 歧义（壁环 vs 全断面），一律排除；
    2. qb > 0 且 length_m 非空（排除抗拔桩与负值）；QB_PARTIAL（未完全动员）排除；
    3. 桩端深度 z_tip = length_m（桩顶假定位于地表）；
    4. 实测 qp = qb_kn / A_tip / 1000（MPa）：
         方桩 A = B²（等效直径 D = 2B/√π）；圆 / 八角桩 A = πD²/4（八角按外接圆）；
    5. σ′v 入口：γ = 18 / γ_sat = 20 kN/m³（数据库 default unit weight）、
       地下水位 zw 取 site_info.water_table（每场地一个工厂）；
    6. CPT 取每场地第一个 sounding。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

SITE_CSV = os.path.join(_HERE, "ICL_sand_2015", "icl_site_info_s2.csv")
PILE_CSV = os.path.join(_HERE, "ICL_sand_2015", "icl_pile_index_s2.csv")
CPT_CSV = os.path.join(_HERE, "ICL_sand_2015", "icl_cpt_data_s2.csv")

# 数据库默认重度（comments 注明 unit weight applies the default value）
GAMMA, GAMMA_SAT = 18.0, 20.0


def load_tables():
    """返回 (site_info, pile_index, cpt_data)，sheet 列已去首尾空格。"""
    si = pd.read_csv(SITE_CSV)
    pi = pd.read_csv(PILE_CSV)
    cp = pd.read_csv(CPT_CSV)
    for d in (si, pi, cp):
        d["sheet"] = d["sheet"].astype(str).str.strip()
    return si, pi, cp


def site_cpt(cp, sheet):
    """某场地第一个 sounding 的 (z, qc)，已剔除非有限值。"""
    sub = cp[cp["sheet"] == sheet]
    if sub.empty:
        return None
    snd = sub["sounding"].iloc[0]
    g = sub[sub["sounding"] == snd]
    z = g["depth_m"].to_numpy(float)
    qc = g["qc_MPa"].to_numpy(float)
    fin = np.isfinite(z) & np.isfinite(qc)
    return z[fin], qc[fin]


def pile_area_D(row):
    """闭口 / 实心桩的 (桩端面积 A m², 等效直径 D m)。

    方桩：A = B²、D = 2B/√π（面积等效）；圆 / 八角桩：A = πD²/4（八角按外接圆）。
    """
    t = str(row["pile_type"]).lower()
    d_mm = float(row["outer_dia_mm"])
    if "square" in t:
        B = d_mm / 1000.0
        return B * B, 2.0 * B / np.sqrt(np.pi)
    D = d_mm / 1000.0
    return 0.25 * np.pi * D * D, D


def make_sigma_v(si_indexed, sheet):
    """场地 σ′v 工厂：γ = 18 / γ_sat = 20 kN/m³、zw 取 site_info（缺资料取 0）。

    返回 callable(z)（kPa），供 prop_window.proposed_at 的应力入口；
    水位缺测（NaN）时按 zw = 0 处理。
    """
    from methods import prop_phi_cpt as PH

    zw = si_indexed.loc[sheet, "water_table"] if sheet in si_indexed.index else np.nan
    zw = 0.0 if pd.isna(zw) else float(zw)
    return lambda z: PH.sigma_v_eff(z, gamma=GAMMA, gamma_sat=GAMMA_SAT, zw=zw)


def closed_pile_candidates():
    """闭口 / 实心 + qb>0 + QB_PARTIAL 排除的候选桩 DataFrame（含面积与 σ′v 工厂）。"""
    si, pi, cp = load_tables()
    si_i = si.set_index("sheet")
    rows = []
    for _, r in pi.iterrows():
        sh = r["sheet"]
        t = str(r["pile_type"]).lower()
        if "open-ended" in t:
            continue                       # 开口桩：端阻面积含 plugging 歧义
        qb, Lm = r["qb_kn"], r["length_m"]
        if pd.isna(qb) or qb <= 0 or pd.isna(Lm):
            continue                       # 抗拔桩 / 负值 / 无桩长
        if "QB_PARTIAL" in str(r["pile_flag"]):
            continue                       # 端阻未完全动员
        g = site_cpt(cp, sh)
        if g is None:
            continue
        A, D = pile_area_D(r)
        rows.append(dict(
            sheet=sh, pile=r["pile_id"], pile_type=r["pile_type"],
            flag=str(r["pile_flag"]), D=D, A=A, z_tip=float(Lm),
            qb_kn=float(qb), qp_meas=float(qb) / A / 1000.0,
            sigma_v=make_sigma_v(si_i, sh),
        ))
    return pd.DataFrame(rows)
