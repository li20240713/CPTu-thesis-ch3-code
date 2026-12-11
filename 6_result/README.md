# 6_result — 各场地数据的结果汇总

按场地存放「场地级结果」（结果表 / 指标汇总），命名沿用全库场地标识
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
out_csv = paths.result("Duffy2024_metrics.csv")
```

## 内容清单（2026-12-11 自 0_Data/generated/validation/ 迁入）

| 文件 | 内容 | 产出脚本 |
| --- | --- | --- |
| `Duffy2024_metrics.csv` 等 10 个 `<场地>_metrics.csv` | 各场地逐桩逐方法验证指标（RMSE / bias / R² / MAPE、逐桩预测值） | `3_apply/` 各场地脚本 |
| `all_sites_metrics.csv` / `all_sites_points.csv` | 7 个主场地汇总指标 / 逐点逐方法预测（509 点） | `3_apply/all_sites_export.py` |
| `all_sites_metrics_master.csv` | 旧 α=0.70 口径对照基线（两个验证脚本 BASELINE 指它） | 历史存档 |
| `ablation_metrics.csv` / `ablation_tl2025_metrics.csv` | 消融试验逐变体 × 逐场地指标长表 | `4_ablation/` |
| `kim2016_*` / `randolph2004_*` / `Zhang_phi_eta_*` / `Lehane_metrics.csv` | 历史存档（锥尺度/线性响应等旧分析），对应脚本已删（`a69a94e`），无脚本可重跑 | — |
