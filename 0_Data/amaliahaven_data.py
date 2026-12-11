"""
0_Data/amaliahaven_data.py — Duffy et al. (2024) 极密实砂场地（荷兰鹿特丹港 Amaliahaven）
数据集（TU Delft / 4TU.ResearchData，CC BY 4.0）加载层。目录名沿用数据自带名称，不随场地标识改名。

**本文件随数据走，放在 0_Data/ 下**：它只做 IO（解析 GEF、读载荷试验 CSV），
不含任何方法/公式，方法与卷积核一律在 methods/。数据换了，改这里；方法换了，不动这里。

数据集位置：0_Data/amaliahaven/
    pile-details.csv        桩号 / 桩型 / 桩顶桩底标高 / 等效直径 / RD 坐标
    site-investigation/cpts/ *.gef（荷兰 GEF-CPT-Report 格式）+ *.xlsx
    load-test/PILE/         PILE_load-distrib_{fbg,bofda}.csv（沿深度轴力，kN）
                            PILE_topside.csv（总荷载 kN + LVDT 位移 mm）
                            PILE_datums.csv（各级加载起止时刻）

导入方式（本文件不在 Code/ 根，需先把 0_Data/ 加进 sys.path）：
    import paths
    paths.add_data_path()          # 把 0_Data/ 插入 sys.path
    from amaliahaven_data import find_cpt, load_pile_details, ...

约定
    * 深度一律换算为 **地表以下深度 z（m，向下为正）**；标高 NAP 记为 z_nap。
    * GEF 中 #ZID 给地表标高，故 z = z_nap_surface − z_nap。
    * 端阻取最深光纤测点轴力（该测点距桩端仅 0.3~0.5 m，其下侧阻可忽略）。
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

import paths

AMH_DIR = paths.data("amaliahaven")
CPT_DIR = os.path.join(AMH_DIR, "site-investigation", "cpts")
LOAD_DIR = os.path.join(AMH_DIR, "load-test")
PILE_CSV = os.path.join(AMH_DIR, "pile-details.csv")

GEF_VOID = -999999.0     # GEF 缺省值
GEF_ENCODING = "cp1252"  # 荷兰语注释含 ë/ï，utf-8 会炸


# ----------------------------------------------------------------------
# GEF 解析
# ----------------------------------------------------------------------
def read_gef(path: str) -> dict:
    """解析单个 GEF-CPT 文件，返回 dict（含 depth / qc / fs / Rf 数组）。

    返回键：testid, x, y, z_surface, z_end, columns(list of dict),
            depth(np.ndarray, 地表下 m), qc(MPa), fs(MPa), rf(%), dz(中位步距)
    """
    with open(path, "r", encoding=GEF_ENCODING, errors="replace") as fh:
        raw = fh.read()

    # ---- 头部 ----
    head_txt, _, body = raw.partition("#EOH=")
    header = {}
    columns = []
    for line in head_txt.splitlines():
        line = line.strip()
        if not line.startswith("#"):
            continue
        key, _, val = line.lstrip("#").partition("=")
        key, val = key.strip(), val.strip()
        if key == "COLUMNINFO":
            parts = [p.strip() for p in val.split(",")]
            if len(parts) >= 4:
                columns.append({
                    "index": int(parts[0]), "unit": parts[1],
                    "name": parts[2], "code": int(parts[3]),
                })
        else:
            header[key] = val

    sep = (header.get("COLUMNSEPARATOR") or ";").strip()
    rec = (header.get("RECORDSEPARATOR") or "!").strip()

    # ---- 数据段 ----
    rows = []
    for line in body.split(rec):
        line = line.strip().lstrip("\n")
        if not line:
            continue
        rows.append([c.strip() for c in line.split(sep)])

    arr = np.array([[np.nan if c == "" else _to_float(c) for c in r] for r in rows])
    arr = np.where(arr == GEF_VOID, np.nan, arr)

    # ---- 深度：优先用倾角改正深度列（code 11），否则用贯入长度（code 1）----
    def col_of(code, name_kw=None, default=None):
        for c in columns:
            if c["code"] == code:
                return c["index"] - 1
        if name_kw:
            for c in columns:
                if name_kw.lower() in c["name"].lower():
                    return c["index"] - 1
        return default

    i_depth = col_of(11, "diepte", 0)          # gecorrigeerde diepte / 深度
    i_len = col_of(1, "lengte", 0)             # sondeerlengte
    i_qc = col_of(2, "weerstand", 1)           # conusweerstand
    i_fs = col_of(3, "wrijving", 2)            # plaatselijke wrijving
    i_rf = col_of(4, "wrijvingsgetal", 3)      # wrijvingsgetal (%)

    def take(i):
        if i is None or i >= arr.shape[1]:
            return np.full(arr.shape[0], np.nan)
        return arr[:, i].astype(float)

    depth = take(i_depth)
    if np.all(~np.isfinite(depth)):
        depth = take(i_len)

    # 地表标高（NAP）：#ZID= 31000, 3.94, 0.05
    z_surface = np.nan
    if "ZID" in header:
        try:
            z_surface = float(header["ZID"].split(",")[1])
        except (IndexError, ValueError):
            pass

    xy = (np.nan, np.nan)
    if "XYID" in header:
        try:
            p = header["XYID"].split(",")
            xy = (float(p[1]), float(p[2]))
        except (IndexError, ValueError):
            pass

    d = np.diff(depth)
    d = d[np.isfinite(d) & (d > 0)]
    dz = float(np.median(d)) if d.size else np.nan

    return {
        "testid": header.get("TESTID", os.path.basename(path)),
        "path": path,
        "x": xy[0], "y": xy[1], "z_surface": z_surface,
        "columns": columns,
        "depth": depth,
        "qc": take(i_qc),
        "fs": take(i_fs),
        "rf": take(i_rf),
        "dz": dz,
        "z_end": float(np.nanmax(depth)) if np.any(np.isfinite(depth)) else np.nan,
    }


def _to_float(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return np.nan


def load_pile_details() -> pd.DataFrame:
    """桩基本信息表（去掉尾部空行）。"""
    df = pd.read_csv(PILE_CSV)
    return df.dropna(subset=["pile"]).reset_index(drop=True)


def find_cpt(pile: str) -> dict | None:
    """按桩号找桩位 CPT（I.001067_Pxx.gef）。"""
    p = os.path.join(CPT_DIR, f"I.001067_{pile}.gef")
    return read_gef(p) if os.path.exists(p) else None


# ----------------------------------------------------------------------
# 载荷试验
# ----------------------------------------------------------------------
def load_datums(pile: str) -> pd.DataFrame:
    """加载分级时刻表，解析为 datetime。"""
    df = pd.read_csv(os.path.join(LOAD_DIR, pile, f"{pile}_datums.csv"))
    # 时间格式不统一：多数为 dd/mm/YYYY HH:MM，部分带秒（如 P04/P05/P07/P08）。
    # 固定 format 会把带秒的整列判为 NaT，故交给 dayfirst=True 自动推断。
    for c in df.columns:
        if c.lower().startswith(("start", "end")):
            df[c] = pd.to_datetime(df[c], dayfirst=True, errors="coerce")
    return df


def load_topside(pile: str) -> pd.DataFrame:
    """桩顶量测：timestamp / lvdt1-4 / F_total(kN)。"""
    df = pd.read_csv(os.path.join(LOAD_DIR, pile, f"{pile}_topside.csv"), index_col=0)
    df["timestamp"] = pd.to_datetime(df["timestamp"], dayfirst=True, errors="coerce")
    return df


def load_load_distrib(pile: str, sensor: str = "fbg") -> pd.DataFrame:
    """沿深度轴力：行=时间，列=测点标高（m NAP），值=轴力 kN。"""
    df = pd.read_csv(os.path.join(LOAD_DIR, pile, f"{pile}_load-distrib_{sensor}.csv"))
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


def gauge_levels(df: pd.DataFrame) -> np.ndarray:
    """轴力表的测点标高（m NAP），按由浅到深排序。"""
    lv = [float(c) for c in df.columns if re.fullmatch(r"-?\d+(\.\d+)?", str(c))]
    return np.array(sorted(lv, reverse=True))


def tip_resistance_series(pile: str, sensor: str = "fbg") -> pd.DataFrame:
    """最深测点轴力时间序列（≈桩端阻力 Q_tip，kN）。"""
    df = load_load_distrib(pile, sensor)
    lv = gauge_levels(df)
    deepest = str(lv[-1])
    out = df[["timestamp", deepest]].copy()
    out.columns = ["timestamp", "Q_tip_kN"]
    return out.dropna().reset_index(drop=True)
