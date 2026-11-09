# 0Data/generated — 脚本生成的数据文件

与 `0Data/` 下其他子目录的区别：**这里的文件都是脚本跑出来的，删了可以重跑复现**；
其余子目录（Lehane_1994 / 2020_zhang / T&L2025 / amaliahaven）放的是**来源数据**，不可再生成。

图件（SVG）仍在 `2Output/` 下；这里只放数据（CSV/表）。

## 子目录

| 目录 | 内容 | 由谁生成 |
| --- | --- | --- |
| `method_geometry/` | 核与破坏机构的几何参数表：χ–φ 关系、d_d/D、L/D、ξ_max | `1_method/prop_chi_phi.py` |
| `validation/` | 标定与验证的评价指标：RMSE / bias / R² / MAPE、逐桩预测值 | `3_apply/sand_zhang2020_cpt_pile.py`<br>`3_apply/other_tl2025_cpt_pile.py`、`3_apply/clay_lehane1994_cpt_pile.py`<br>`3_apply/sand_amaliahaven_cpt_pile.py`、`3_apply/clay_kou2018_cpt_pile.py`<br>`3_apply/sand_bittar2022_cpt_pile.py`、`3_apply/clay_lehane2003_cpt_pile.py`<br>`3_apply/all_sites_cpt_pile.py`（all_sites_metrics / all_sites_points）<br>`5_parameter_analysis/sand_kim2016_cpt.py`、`5_parameter_analysis/clay_randolph2004_cpt_linearity.py` |
| `application/` | 工程应用算例的逐桩结果 | `3_apply/` 下脚本 |

## 用法

```python
import paths
csv = paths.generated("method_geometry", "chi_phi_table.csv")
```

新增主题时在 `paths.generated()` 的 docstring 里补一行说明，并在这里登记。
