# -*- coding: utf-8 -*-
"""
0_Data/Niazi_dataset/niazi_qb98_data.py — Niazi Qb98 数据库加载层。

数据
----
    0_Data/Niazi_dataset/（用户 2026-11-16 提供）：
      piles_Qb98.csv                     98 根受压桩主表（桩↔CPT↔土层三级关联）
      cpt_profiles/niazi_pdf/site*.csv   54 个场地 PDF 数字化剖面（depth_m, qt_MPa, fs, u2, vs）
      cpt_profiles/excel/NO_*_cpt.csv    3 个 SELF 场地 Excel 原始 CPT（depth_m, qc_MPa, fs, u2）
      soil_data/site_soil_types.csv      场地土类描述（Table E.1，无逐层）
    来源：Niazi 博士论文附录 E（95 桩）+ SELF 工作簿（3 桩）；qb 实测 70 / 多方法均值 28。

口径（2026-11-16 用户定，供 qp 预测验证；当日变体比较后采用**放宽口径 B1**）
----
    1. 桩筛选——剔除**钻孔桩**，保留打入/静压的闭口实心桩 + 开口桩 + PTC
       （2026-11-16 用户拍板 B1）：
       沉桩方式 ∈ {D 打入, J 静压} 且 pile_type ∈ {CE-S, CE-SC 带桩靴, C-C,
       OE-S, OE-SC, PTC}；
       剔除：钻孔桩（DS=B-CIS 48、CFA=A 4、Bored 3、螺杆桩 Fundex/De Waal/Olivier/
       Omega/Atlas=A 15，合计 70 根）。
       **开口桩（OE-S 11 + OE-SC 3）按外径全截面折算**（隐含完全堵塞假定，
       同 Kou2018 口径；ICL2015 为排除口径，两库差异须在正文交代）；
       **PTC 1 根（GEB N1）保留**——曾因 Qb=100 kN 对 36 m 桩预判异常，实测
       预测比 1.12 为全场最准点之一，预判有误。
       ⇒ **黏土组 16 桩候选**（变体比较：闭口基线 n=7 RMSE 1.36 MPa → 放宽
       n=16 RMSE 1.08 MPa，样本 ×2.3 而 RMSE −21%，故取 B1）。
       另两根黏土组桩正当出局：MOTH PRS B（CPT 有效剖面只到 74.6 m，桩端
       78 m 超出）、PT LDP（桩端 40 m > CPT 38.9 m）。
    2. 土性——按场地土类描述逐场地判砂/黏，**粉土归黏土口径**（同 Zhang2020 先例）；
       混合场地判持力主体，黏土为主场地中**桩端落在砂性层的桩剔除**（用户规则）：
         UBC PRS 3（site 41）：桩端 16.8 m 正处软黏土→中密砂界面（qt 0.8→9.2 MPa 跳变）；
         TH212 B10038-1（site 62）：桩端 15.9 m 处硬黏土表壳→密砂界面（上 1 m 即 49/25 MPa）；
         WRBB 1（site 69）：桩端 45 m 落在下卧砂层（qt≈14.7 MPa）。
       砂土组暂不跑脚本（用户 2026-11-16：去掉砂土）；TH52 PAT2（site 63）
       桩长 42.3 m > CPT 深 33.7 m，超出剔除。
    3. qt ≈ qc（锥面积比修正 <5%，黏土更小），直接作 qc 入管线（README 注明）。
    4. σ′v：γ = 18 / γ_sat = 20 kN/m³（同 ICL 口径）。**水位缺资料**：u₂ 列虽名为
       kPa、实为 MPa（数字化标定口径），且黏土中 u₂ 含贯入超孔压、不反映静水位，
       故黏土组不做 u₂ 反演，统一取 zw = 0（最低 σ′v 口径）——黏土窗口宽度为
       常数倍 D，对 σ′v 钝感，影响有限，正文交代。water_table_from_u2 保留给
       砂土组备用（内置 kPa/MPa 单位自检）。
    5. 实测 qp = Qb_kN / (πD²/4) / 1000（闭口圆截面）；z_tip = L_m（桩顶位于地表）。
    6. CPT 数字化采样 0.1–0.2 m，统一线性插值到 dz = 0.01 m
       （小径桩窗口 <0.3 m，需满足 qc_avg 的 min_points 门槛；不引入新信息）。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

PILE_CSV = os.path.join(_HERE, "piles_Qb98.csv")
SOIL_CSV = os.path.join(_HERE, "soil_data", "site_soil_types.csv")

# 数据库默认重度（同 ICL2015 口径）
GAMMA, GAMMA_SAT = 18.0, 20.0
DZ_RESAMPLE = 0.01           # CPT 重采样步长 (m)

# ------------------------------------------------------------- 场地土性归类
# key = site_key；判据 = 场地土类描述（site_soil_types.csv），2026-11-16 用户规则。
SITE_SOIL = {
    # ---- 黏土场地（粉土归黏土口径） ----
    "8":   ("clay", "风化伦敦黏土"),
    "19":  ("clay", "粉土覆硬黏土（Merville）"),
    "23":  ("clay", "厚层软-硬粉质黏土（GEB）"),
    "27":  ("clay", "极软黏土（Guanabara Bay）"),
    "34":  ("clay", "软有机质黏质粉土（sleech）"),
    "39":  ("clay", "纹理黏质粉土为主，下卧砾砂（混合；DRS P-I 桩端 qt≈5 无砂跳变，存疑保留）"),
    "41":  ("clay", "软粉质黏土为主，下卧中密砂（混合）"),
    "42":  ("clay", "软粉质黏土为主，下卧中密砂（混合，同 41）"),
    "44":  ("clay", "8 m 填砂下软-中黏土"),
    "45":  ("clay", "硅藻土泥岩（Noto；特殊土，单独标注）"),
    "50A": ("clay", "粉/黏/砂互层覆厚层粉质黏土（混合）"),
    "53":  ("clay", "软粉质黏土为主，上覆黏质粉砂（混合）"),
    "54":  ("clay", "均匀软粉质黏土（SF Bay Mud）"),
    "57":  ("clay", "5 m 以下敏感黏土"),
    "59B": ("clay", "粉土为主多层土"),
    # ---- 砂土场地 ----
    "3":   ("sand", "极密实细砂（Blessington）"),
    "14":  ("sand", "密-极密砂（Dunkirk）"),
    "15":  ("sand", "粉砂/粉土/黏土覆极密砂（EURIPIDES 1）"),
    "16":  ("sand", "同 15（EURIPIDES 2）"),
    "30":  ("sand", "松散-中密粗砂（Holmen）"),
    "33":  ("sand", "残积粉质砂-砂质粉土（Piedmont）"),
    "40":  ("sand", "冰碛砾砂"),
    "48":  ("clay", "极粉质黏土-粉土（Pentre；粉土归黏土口径）"),
    "63":  ("sand", "砾砂夹薄黏层（砂为主）"),
    "70":  ("sand", "砂夹断续粉/黏薄层（砂为主）"),
    # ---- 混合场地（黏土为主，候选桩桩端在砂性层，剔除） ----
    "62":  ("drop", "硬黏土表壳下卧密砂；TH212 桩端 15.9 m 处界面"),
    "69":  ("drop", "粉土/砂质粉土下卧砂层；WRBB 1 桩端 45 m 在砂层"),
}

# 桩级剔除（黏土为主场地中桩端落在砂性层/界面者；2026-11-16 用户规则）
DROP_PILES = {
    "UBC PRS 3": "site 41 黏土为主，桩端 16.8 m 正处软黏土→中密砂界面"
                 "（qt 0.8→9.2 MPa 跳变），按砂土部分剔除",
}

# 桩型口径：B1 放宽口径为正式口径（2026-11-16 用户拍板）——钻孔桩剔除，
# 开口桩（全截面折算，同 Kou2018）与 PTC 保留；参数默认值即正式口径，
# include_open=False / include_ptc=False 仅供敏感性对照。
KEEP_PILE_TYPES = {"CE-S", "CE-SC", "C-C"}          # 闭口实心打入/静压桩
OPEN_PILE_TYPES = {"OE-S", "OE-SC"}                  # 开口桩（B1 起保留，全截面折算）
KEEP_INSTALLATION = {"D", "J"}                       # 打入 / 静压
EXCLUDE_PILE_TYPES = {"PTC"}                         # 螺旋桩（B1 起保留）


def load_tables():
    """返回 (piles, soil_types)。piles 为 98 桩主表原样。"""
    piles = pd.read_csv(PILE_CSV)
    soil = pd.read_csv(SOIL_CSV)
    return piles, soil


def load_cpt(rel_path):
    """读单份 CPT 剖面 → (z, q, u2)（q = qt 或 qc，MPa；无 u2 列则全 NaN）。"""
    d = pd.read_csv(os.path.join(_HERE, rel_path))
    qcol = "qt_MPa" if "qt_MPa" in d.columns else "qc_MPa"
    ucol = "u2_kPa" if "u2_kPa" in d.columns else None
    z = d["depth_m"].to_numpy(float)
    q = d[qcol].to_numpy(float)
    u2 = d[ucol].to_numpy(float) if ucol else np.full_like(z, np.nan)
    fin = np.isfinite(z) & np.isfinite(q)
    return z[fin], q[fin], u2[fin] if ucol else np.full(fin.sum(), np.nan)


def water_table_from_u2(z, u2):
    """由 u₂ 剖面反演水位 zw (m)（仅砂土段有效；黏土含超孔压不可用）。

    内置单位自检：u₂ 列名为 kPa 但数字化实为 MPa——深部 u₂ 中位数若小于
    0.05×静水压力则按 MPa×1000 换算。zw = z − u₂/9.81，取 u₂ > 0.3×静水压力
    段的中位数；无有效 u₂ 时返回 (0.0, "assumed")。
    """
    ok0 = np.isfinite(u2) & (z > 3.0)
    if ok0.sum() >= 10:
        scale = 1.0
        ratio = np.median(u2[ok0]) / (9.81 * np.median(z[ok0]))
        if 0 < ratio < 0.05:
            scale = 1000.0                      # 实为 MPa
        u2s = u2 * scale
        ok = ok0 & (u2s > 0.3 * 9.81 * z)
        if ok.sum() >= 5:
            zw_i = z[ok] - u2s[ok] / 9.81
            zw_i = zw_i[(zw_i > 0) & (zw_i < np.max(z))]
            if zw_i.size:
                return float(np.median(zw_i)), "u2_inferred"
    return 0.0, "assumed"


def resampled(z, q, dz=DZ_RESAMPLE):
    """线性插值到均匀网格（窗口内点数门槛；不引入新信息）。"""
    zg = np.arange(z.min(), z.max() + 1e-9, dz)
    return zg, np.interp(zg, z, q)


def filtered_piles(include_open=True, include_ptc=True):
    """第 1 步筛选后的候选桩（正式口径 B1：18 根 = 闭口实心 14 + 开口 3 + PTC 1）。

    include_open=True 保留开口桩（OE-S/OE-SC，按外径全截面折算，同 Kou2018 口径）；
    include_ptc=True 保留 PTC 螺旋桩（GEB N1）。关闭任一开关即回退敏感性对照口径。
    """
    piles, _ = load_tables()
    m = piles["installation"].isin(KEEP_INSTALLATION)
    types = set(KEEP_PILE_TYPES)
    if include_open:
        types |= OPEN_PILE_TYPES
    if include_ptc:
        types |= EXCLUDE_PILE_TYPES      # PTC 默认在排除集，放宽时加回白名单
    m &= piles["pile_type"].isin(types)
    return piles[m].copy()


def pile_area_D(D_m):
    """闭口圆截面的 (A m², D m)。"""
    return 0.25 * np.pi * D_m * D_m, float(D_m)


def candidates_by_soil(group, include_open=True, include_ptc=True):
    """按土性组（'sand' / 'clay'）返回候选桩 DataFrame，每桩含重采样剖面与 σ′v 工厂。"""
    from methods import prop_phi_cpt as PH

    piles, _ = load_tables()
    rows = []
    for _, r in filtered_piles(include_open=include_open,
                               include_ptc=include_ptc).iterrows():
        grp, note = SITE_SOIL.get(str(r["site_key"]), (None, "未归类"))
        if grp != group:
            continue
        if str(r["pile_id"]) in DROP_PILES:
            continue                        # 黏土为主场地中桩端在砂性层
        z, q, u2 = load_cpt(str(r["cpt_file"]))
        if group == "clay":
            # 黏土组不做 u₂ 水位反演（u₂ 含贯入超孔压），统一 zw = 0
            zw, zw_src = 0.0, "assumed"
        else:
            zw, zw_src = water_table_from_u2(z, u2)
        A, D = pile_area_D(float(r["D_m"]))
        z_tip = float(r["L_m"])
        if z_tip > float(z.max()):
            continue                        # 桩端超出 CPT 深度（本库无此情形）
        zg, qg = resampled(z, q)
        sv = lambda zz, _zw=zw: PH.sigma_v_eff(
            zz, gamma=GAMMA, gamma_sat=GAMMA_SAT, zw=_zw)
        rows.append(dict(
            site=str(r["site_key"]), pile=r["pile_id"], pile_type=r["pile_type"],
            D=D, A=A, z_tip=z_tip,
            qb_kn=float(r["Qb_kN"]), Qb_source=r["Qb_source"],
            qp_meas=float(r["Qb_kN"]) / A / 1000.0,
            tip_qt=float(r["tip_qt_MPa"]),
            zw=zw, zw_src=zw_src, soil_note=note,
            z=zg, qc=qg, sigma_v=sv,
        ))
    return pd.DataFrame(rows)
