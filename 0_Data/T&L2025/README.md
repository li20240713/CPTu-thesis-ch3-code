# Tian & Lehane (2025) — Forrestdale 层状砂双桩径模型桩（演示场地）

## 1 来源

| 项 | 内容 |
|---|---|
| 文献 | Tian Y., Lehane B.M. (2025). *The influence of soil layering and penetrometer diameter on penetration resistance.* **Canadian Geotechnical Journal** 62: 1–17 |
| 试验场 | **Forrestdale test site**，澳大利亚珀斯（Western Australia）；层状砂剖面 |
| 本目录文件 | `qc_raw.xlsx`、`qp_65mm_raw.xlsx`、`qp_100mm_raw.xlsx`（原始 Excel，未改动） |
| 用途 | 本文方法的**砂土演示场地**：六方法横比管线自洽性检查 + 层状土权重消融的单场地案例。**不进第 3 章汇总统计、不作论文定量依据** |
| 溯源现状 | 文献与产地 2026-11-18 补录（见 `6_doc/data_info.md` §2）；土性 2026-11-20 统一为砂土（层状砂）。原始 Excel 的数字化过程未随数据记录，原文 PDF 待补入后核对场址细节（`data_info.md` §5 第 4 条） |

## 2 数据文件变量

| 文件 | 列 | 总行数 | 深度 z (m) | 数值范围 (MPa) |
|---|---|---|---|---|
| `qc_raw.xlsx` | `qc_MPa`, `depth_m` | 136 | 3.006–5.462 | qc 1.42–71.49 |
| `qp_65mm_raw.xlsx` | `depth_m`, `qp_65mm_MPa` | 92 | 3.013–5.468 | qp 3.97–68.65 |
| `qp_100mm_raw.xlsx` | `depth_m`, `qp_100mm_MPa` | 66 | 3.006–4.853 | qp 1.13–34.04 |

- ⚠ `qc_raw.xlsx` 的列顺序为**先数值后深度**（`qc_MPa`, `depth_m`），两份 qp 文件相反（`depth_m` 在前）。加载层 `load_tl2025()` 按列名取值，不依赖列序。
- 实测 qp 为**沿贯入深度的连续记录**（65 mm 92 点、100 mm 66 点），不是离散桩端停置点；预测—实测按曲线逐点配对。
- 深度基准为地表下 z (m)；100 mm 桩的贯入记录比 65 mm 浅约 0.6 m。
- 应用窗 `Z_RANGE = (3.0, 4.9) m`、`STEP = 0.05`，沿用早期 `predict_qp.py`（已归档）口径。窗内实测点 **65 mm 70 + 100 mm 66 = 136**，本文有效 **128**（其余因窗口覆盖率不足被 `MIN_COV = 0.8` 剔除）。

## 3 场地与参数

- 土性：**砂土（层状砂）**。2026-11-16 确认为砂土、2026-11-20 标签统一；原 `other` 土性仅为兼容别名，现行场地不再使用。
- 桩型：两种桩径的模型桩，D = **65 mm** 与 **100 mm**（数据未含桩型字段，按文献模型桩处理）。
- 应力：σ′ᵥ 取 `methods/prop_window.sigma_v_default`（γ′ ≈ 17 kN/m³）；De Beer 的 Step 2 重度同取 17 kN/m³（2026-11-20 口径统一）。
- α：本文砂土 α = 0.70（NEN，`methods/prop_kernel.alpha_for`）；Koppejan 0.70、LCPC `alpha_lcpc(D)`、de Boorder 0.74、T&L2025 法 0.70；De Beer 不乘 α。

## 4 使用口径

- 单场地六方法：`3_apply/sand_tl2025_cpt_pile.py` → 图 3-14（2×2 双桩径曲线对比 + 1:1 对数），指标 `0_Data/generated/validation/TL2025_metrics.csv`。
- 消融案例：`4_ablation/prop_ablation_tl2025.py` → 图 3-7（仅 **65 mm 的 W 组**权重消融）；**α = 0.60 为试验口径**，正式口径 0.70，指标 `ablation_tl2025_metrics.csv`。
- 全场地导出：`3_apply/all_sites_export.py` 记 `SITE_SOIL["T&L2025"] = "sand"`，CSV `soil` 列为 `sand`；但**不进砂土组均值**（`site_metrics_summary.py` 的 `GROUPS` 只含 Bittar2022 / Duffy2024 / ICL2015），也不计入 7 场地 470 点汇总。
- 尺度提示：D = 65 / 100 mm 远小于工程桩，窗口按 D 缩放后仅 ±0.1–0.2 m 量级。本场地主要用于层状土下的管线演示与方法自洽性检查，不能代替足尺砂土场地验证。
