# 6_result — 各场地数据的结果汇总

按场地存放「场地级结果」（结果表 / 指标汇总），目录命名沿用全库场地标识
（文献第一作者 + 年份，如 `Duffy2024`、`Kou2018`）。

## 与其他目录的分工

| 目录 | 放什么 |
|---|---|
| `0_Data/` | 来源数据（文献/场地原始数据，不可再生） |
| `0_Data/generated/` | 脚本运行中产出的中间数据（几何参数表、工程应用明细） |
| `5_Output/` | 正式图件（SVG，按阶段分目录） |
| `6_result/` | **各场地的结果汇总**（验证/消融指标明细，由 `3_apply/` `4_ablation/` 脚本产出） |

## 使用入口

脚本内通过 `paths.result()` 取路径（自动建目录）：

```python
import paths
out_csv = paths.result("Duffy2024", "Duffy2024_metrics.csv")
```

## 目录结构（2026-12-11 按场地分目录）

| 子目录 | 内容 | 产出脚本 |
| --- | --- | --- |
| `Duffy2024/` | `Duffy2024_metrics.csv`（逐桩逐方法验证指标） | `3_apply/sand_duffy2024_cpt_pile.py` |
| `Bittar2022/` | `sand_bittar2022_metrics.csv` | `3_apply/sand_bittar2022_cpt_pile.py` |
| `ICL2015/` | `ICL2015_metrics.csv` | `3_apply/sand_icl2015_cpt_pile.py` |
| `TL2025/` | `TL2025_metrics.csv`（演示场地，不进汇总统计） | `3_apply/sand_tl2025_cpt_pile.py` |
| `Kou2018/` | `clay_kou2018_metrics.csv` | `3_apply/clay_kou2018_cpt_pile.py` |
| `Lehane1994/` | `Lehane_metrics.csv` | `3_apply/clay_lehane1994_cpt_pile.py` |
| `Lehane2003/` | `clay_lehane2003_metrics.csv` | `3_apply/clay_lehane2003_cpt_pile.py` |
| `Niazi2014/` | `Niazi2014_metrics.csv`（B1 口径，逐桩长表） | `3_apply/clay_niazi2014_cpt_pile.py` |
| `Zhang2020/` | `Zhang2020_clay_metrics.csv`（P3 记录） | `3_apply/clay_zhang2020_cpt_pile.py` |
| `Yang2006/` | `yang2006_sand_metrics.csv`（标定场地参数响应） | `1_analysis/proposed/prop_sand_yang2006.py` |
| `MoYu2017/` | `moyu2017_clay_metrics.csv`（标定场地参数响应） | `1_analysis/proposed/prop_clay_moyu2017.py` |
| `all_sites/` | `all_sites_metrics.csv` / `all_sites_points.csv`（7 主场地逐点，509 点）<br>`all_sites_metrics_master.csv`（旧 α=0.70 口径对照基线，两个验证脚本 BASELINE 指它） | `3_apply/all_sites_export.py` |
| `ablation/` | `ablation_metrics.csv`（逐变体 × 逐场地长表）/ `ablation_tl2025_metrics.csv` | `4_ablation/` |
| `archive/` | `kim2016_*` / `randolph2004_*` / `Zhang_phi_eta_metrics.csv`（历史存档，对应脚本已随 `a69a94e` 删除，无脚本可重跑） | — |
