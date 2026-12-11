# 0_Data/generated — 脚本生成的数据文件

与 `0_Data/` 下其他子目录的区别：**这里的文件都是脚本跑出来的，删了可以重跑复现**；
其余子目录（Lehane_1994 / 2020_zhang / T&L2025 / amaliahaven）放的是**来源数据**，不可再生成。

图件（SVG）仍在 `5_Output/` 下；这里只放数据（CSV/表）。

## 子目录

| 目录 | 内容 | 由谁生成 |
| --- | --- | --- |
| `method_geometry/` | 核与窗口的几何参数表：核特征数值（半宽、截断权重、等效半宽）、两条窗口的 H/D、I_r、ζ 与截断质量损失 | `1_method/prop_kernel_shape.py`（kernel_table）、`1_method/prop_window_law.py`（window_table） |
| `validation/` | 标定与验证的评价指标：RMSE / bias / R² / MAPE、逐桩预测值 | `3_apply/clay_zhang2020_cpt_pile.py`（Zhang2020_clay_metrics，P3 记录）<br>`3_apply/sand_tl2025_cpt_pile.py`、`3_apply/clay_lehane1994_cpt_pile.py`<br>`3_apply/sand_duffy2024_cpt_pile.py`、`3_apply/clay_kou2018_cpt_pile.py`<br>`3_apply/sand_bittar2022_cpt_pile.py`、`3_apply/clay_lehane2003_cpt_pile.py`<br>`3_apply/all_sites_export.py`（all_sites_metrics / all_sites_points；points 含 pile 列：Duffy2024 = P02/P09/P10、Zhang2020 = P3，其余为空）<br>⚠ 历史锥尺度 CSV（`kim2016_*` / `randolph2004_*`）对应脚本已随提交 `a69a94e` 删除，为历史存档无脚本可重跑；`ablation_metrics.csv` 由 `4_ablation/prop_ablation_study.py` 生成（2026-11-19） |
| `application/` | 工程应用算例的逐桩结果 | `3_apply/` 下脚本 |

## 用法

```python
import paths
csv = paths.generated("method_geometry", "window_table.csv")
```

新增主题时在 `paths.generated()` 的 docstring 里补一行说明，并在这里登记。
