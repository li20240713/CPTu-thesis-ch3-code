# 0_Data/generated — 脚本生成的数据文件

与 `0_Data/` 下其他子目录的区别：**这里的文件都是脚本跑出来的，删了可以重跑复现**；
其余子目录（Lehane_1994 / 2020_zhang / T&L2025 / amaliahaven）放的是**来源数据**，不可再生成。

图件（SVG）仍在 `5_Output/` 下；这里只放数据（CSV/表）。

## 子目录

| 目录 | 内容 | 由谁生成 |
| --- | --- | --- |
| `method_geometry/` | 核与窗口的几何参数表：核特征数值（半宽、截断权重、等效半宽）、两条窗口的 H/D、I_r、ζ 与截断质量损失 | `1_analysis/proposed/prop_kernel_shape.py`（kernel_table）、`1_analysis/proposed/prop_window_law.py`（window_table） |
| `application/` | 工程应用算例的逐桩结果 | `3_apply/` 下脚本 |

> 原/validation/（各场地验证与消融指标明细）已于 2026-12-11 迁至根目录 `6_result/`。

## 用法

```python
import paths
csv = paths.generated("method_geometry", "window_table.csv")
```

新增主题时在 `paths.generated()` 的 docstring 里补一行说明，并在这里登记。
