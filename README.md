# 第三章代码 · CPTu 锥尖阻力卷积预测桩端阻力

> **公开说明（2026-12-14）**：本仓库为**代码版**——仅包含方法实现、脚本与结果指标（`6_result/`）。
> 原始场地数据（`0_Data/` 下的 csv/xlsx/mat）、文献数据表（`2_literature/` 下的 xlsx）与
> 论文配套文档（`doc/`）因**数据再分发许可**与**学位论文送审**考虑未纳入版本库，
> 文件保留在作者本地，不影响阅读脚本与复现逻辑；`6_result/` 的指标 CSV 可由脚本重跑生成。

本仓库是大论文**第三章**的配套代码，实现一套以 CPTu 实测锥尖阻力剖面 `qc(z)` 为输入、通过**Boussinesq 弹性加权平均**预测打入桩桩端阻力 `qp` 的方法，并完成文献对照、标定验证与工程应用的图件。

方法的核心是把传统"在桩端上下取一段 `qc` 求平均"的经验做法，替换为带力学依据的连续加权平均（2026-10-22 重构）：

```
qp(z_tip) = α · ∫ qc(z)·w(z − z_tip) dz / ∫ w(z − z_tip) dz
```

其中权重 `w` 取 **Boussinesq 圆盘载荷轴线应力解**（圆盘半径 `a = D/2`，与土性无关），
积分窗口 `[z_tip − H_u, z_tip + H_d]` 由**小孔扩张理论**按土性给出，`α` 按土性取文献折减系数。
现行公式链见 §3，推导与参数依据见 `doc/ch3_s2_derivation.md`。
旧版"由层间强度比 ρ 逐点驱动核形状"的方案已整体移出仓库，存档 `.workbuddy/trash_20261022_legacy/`。

---

## 1. 环境依赖

Python **3.9 及以上**（本仓库在 Python 3.9.12 + Anaconda 下实测通过）。

| 包 | 实测版本 | 在本项目中的作用 |
|---|---|---|
| `numpy` | 1.26.4 | 数组运算、`trapz` 梯形积分（已兼容 numpy ≥ 2.0 的 `trapezoid` 改名） |
| `pandas` | 1.4.2 | 读取 `0_Data/*.xlsx`、线性插值补缺与前后填充 |
| `matplotlib` | 3.9.4 | 全部图件绘制，统一输出 SVG（300 dpi） |
| `scipy` | 1.11.3 | `savgol_filter` Savitzky-Golay 平滑，抑制 `qc` 毛刺 |
| `openpyxl` | 3.0.9 | `pandas.read_excel` 解析 `.xlsx` 的底层引擎，**必需**（未直接 import） |

安装（建议锁版本以复现论文图件）：

```bash
pip install numpy==1.26.4 pandas==1.4.2 matplotlib==3.9.4 scipy==1.11.3 openpyxl==3.0.9
```

若只求跑通、不追求逐像素复现，可直接 `pip install numpy pandas matplotlib scipy openpyxl`。

> 字体说明：图件按论文排版要求使用 **Times New Roman**（英文/数字）+ **SimSun 宋体**（中文），由 `methods/m00_format/plot_style.py` 统一强制。缺字体会出现方框（豆腐块）警告，但不影响代码运行。

---

## 2. 目录结构

```
Code/
├─ 0_Data/                    原始数据（qc 剖面、qp 实测、文献验证数据）
│   └─ generated/            脚本生成的数据文件（几何参数表、验证指标 CSV，见其 README）
├─ 1_analysis/                 本文核/窗口图件脚本 + 文献核对照脚本
├─ 5_Output/                  图件输出（按五阶段编号分目录，不入版本控制）
├─ 3_apply/                  阶段⑤：qp 预测与工程案例
├─ 2_literature/             阶段①：文献方法复现（Unicone / Begemann / UWA-05 / Hammer 2022）
├─ 4_ablation/               消融试验与离心机窗口实证（ablation_study / prop_window 系列）
├─ doc/                    文档与文献（正文配套、data_info.md 场地清单、口径备忘、文献原文）
├─ methods/                  ★ 核心算法库，公式的唯一真相源
├─ paths.py                  统一管理 0_Data / 5_Output 路径，脚本内不写死相对路径
└─ README.md
```

### `methods/` 各模块职责

**本文方案的组件**统一加 `prop_` 前缀，组成一条链
`q_c(z), σ′ᵥ(z) → φ′(prop_phi_cpt) / G(prop_window) → H_u, H_d(prop_window) → q_c,avg(prop_kernel) → ×α(alpha_for) → q_p`：

| 模块 | 职责 |
|---|---|
| `prop_kernel.py` | **本文方法主体**：统一权重 `weight_s` / `boussinesq_weight`（`a = D/2`）、窗口内加权平均 `qc_avg_window`、`predict_qp_window` / `scan_qp_window`、`alpha_for`（α 唯一真相源） |
| `prop_window.py` | **窗口唯一真相源**：`yang_window`（砂，圆柱孔）/ `moyu_window`（黏，球形孔）/ `g0_from_casm` / `g_from_cpt`（`G_max → 0.30·G_max`）/ `window_fn` / `proposed_curves` / `proposed_at` |
| `prop_phi_cpt.py` | Kulhawy–Mayne 由 `q_c` 反演 `φ′`（`phi_from_cpt` / `phi_interpolator`）、有效应力 `sigma_v_eff`，为砂侧窗口提供土性输入 |
| `bd2018.py` / `tl2025.py` / `begemann.py` | B&D (2018)、T&L (2025)、Begemann (1969) 锥尺度滤波核与正/反向滤波（对照基准） |
| `koppejan.py` / `lcpc.py` / `de_border.py` / `de_beer.py` | 四种传统桩端平均技术（`qcavg` / `scan_qcavg` 统一分发，验证对比用） |
| `utils.py` | 数据平滑、`sort_xy`、`get_weights`、`predict_qp` 多方法分发引擎、`DC_STANDARD`（仅服务锥尺度对比方法） |
| `plot_style.py` | 全局绘图格式（字体、刻度、线宽、图例、保存） |

---

## 3. 核心方法（现行体系，2026-11-09 起）

> 现行体系：**统一 Boussinesq 权重 + 小孔扩张窗口 + 分土性 α**；权重与窗口解耦
> （权重形状与尺度均与土性无关，土性差异全部由窗口承载）。公式推导见
> `doc/ch3_s2_derivation.md`，参数与取值依据见 `doc/ch3_s2_parameter_analysis.md`，
> 正文组织见 `doc/ch3_outline.md` 3.2 / 3.3，场地清单见 `doc/data_info.md`。
> 代码真相源：`methods/m02_proposed/prop_kernel.py`（权重 / 卷积 / α）与
> `methods/m02_proposed/prop_window.py`（窗口 / G）。

**定位**：本文是 q_p 预测方法，不承担薄层分辨；链条为
`实测 q_c(z) --窗口内正向加权平均（桩径 D 尺度）--> q_c,avg --×α--> q_p`。

```
q_c,avg = ∫_{z_tip−H_u}^{z_tip+H_d} w(s)·q_c(z) dz / ∫_{z_tip−H_u}^{z_tip+H_d} w(s) dz,   s = z − z_tip
q_p     = α·q_c,avg
```

| 组成 | 表达式 / 取值 | 依据 |
|---|---|---|
| 权重（所有土性通用） | `w(s) = 1 − [s²/(s² + (D/2)²)]^1.5`，圆盘半径 `a = D/2` 恒定；单侧闭式 `∫₀^∞ w ds = 2a`（勿用等距 trapz 直积，尾部高估约 6%） | Boussinesq 圆盘载荷轴线应力解；3/2 次幂来自弹性解，无自由指数 |
| 窗口：砂土（上下不对称） | Yang (2006) 排水圆柱孔扩张，`I_r = G/(p′₀·tanφ′)`、`Δ = 50·I_r^(−1.8)`、`ζ` 闭式 → `H_u`、`H_d`；典型算例 `H_u = 2.00D / H_d = 4.45D` | `prop_window.py: yang_window / sand_window_fn` |
| 窗口：黏土（上下对称） | Mo & Yu (2017) CASM 不排水球形孔扩张，弹塑性边界 `c`，`H_u = H_d = c − D/2 = 2.68D` 恒为常数倍 D（`p′₀` 在比值中约去） | `prop_window.py: moyu_window / clay_window_fn / g0_from_casm` |
| 砂土剪切模量 | `G_max = 1634·q_c^0.25·σ′ᵥ0^0.375`（`q_c`、`σ′ᵥ0` 取 kPa）→ `G = G_SCALE·G_max`，`G_SCALE = 0.30`（操作刚度折减，属口径常数、非拟合参数）；`φ′` 由 Kulhawy–Mayne 反演（0.30 m 平滑、夹断 [25°, 40°]） | Rix & Stokoe (1991/1992)；0.30 的依据是窗口物理合理性，合并指标对 `g_scale` 钝感 |
| 折减 | `q_p = α·q_c,avg`；砂土 `α = 0.70`（NEN 9997-1），黏土 `α(D) = 1 − 0.5·log₁₀(D/36 mm)`（ICP-05 / LCPC），`D > 0.45 m` 不外推 | `prop_kernel.py: alpha_for`（唯一真相源） |

关键性质：核**不含 ρ**（w 与被卷积信号无关 ⇒ 层内线性算子）；权重跨土类统一，
窗口端点由弹塑性闭式给出而非经验截断；`MIN_COV = 0.80` 为窗口覆盖率下限，
覆盖率不足时 `proposed_at` 返回 `nan`，该点不进指标统计。本文核尺度是**桩径 D**，
与 B&D2018 / T&L2025 的**锥径 d_c** 尺度不同；另两条形式差异是正向取代表值
（而非反卷积识别薄层）、窗口端点有力学闭式而非经验标定。

> 旧 χ/η/Prandtl 体系（Prandtl 对数螺旋锚定 `a_eff = χ·D/2`、`ξ_max = 3.17` 等）
> 自 2026-11-09 起整体废弃：模块 `prop_prandtl.py` 已删除，图件逻辑文档归档见 §5。
> 旧体系公式不再维护、不得誊写，如需追溯可由 git 历史恢复。

---

## 4. 运行方式

在仓库根目录执行（脚本已自行处理 `sys.path`，但输出路径以 `Code/` 为基准，故建议在根目录运行）：

```bash
python 2_literature/unicone/unicone.py                       # 图 1
python 2_literature/begemann/begemann.py                     # 图 2
python 2_literature/uwa05/uwa05.py                           # 图 3
python 2_literature/hammer_2022/hammer_2022_sensing_developing_distance.py   # 图 4

python 1_analysis/proposed/prop_kernel_shape.py                    # 图 3-1  本文核形状（Boussinesq 权重 + 窗口截断）
python 1_analysis/proposed/prop_window_law.py                           # 图 3-2  窗口随土性的变化律（砂 Yang / 黏 Mo & Yu）
python 1_analysis/proposed/prop_kernel_mindlin.py                       # 图 3-3  Mindlin 埋入解论证图（本文核 = 不排水极限）
python 3_apply/clay_zhang2020_cpt_pile.py                     # 图 6    Zhang 2020（东营粉土）黏土口径逐桩验证

python 3_apply/sand_tl2025_cpt_pile.py                       # 图 3-14  T&L2025（层状砂，演示）六方法曲线对比 + 1:1 对数（双桩径 2×2）
python 3_apply/clay_lehane1994_cpt_pile.py                    # 图 3-11  Lehane 1994 六方法曲线对比 + 1:1 对数
python 3_apply/sand_duffy2024_cpt_pile.py                     # 仅出 Duffy2024_metrics.csv；原两张正式图 2026-11-20 撤除
python 3_apply/clay_kou2018_cpt_pile.py                       # 黏土边界检验（Kou 2018，暂未编正式图号）
python 3_apply/sand_bittar2022_cpt_pile.py                    # 砂土缩尺检验（Bittar 2022，暂未编正式图号）
python 3_apply/clay_lehane2003_cpt_pile.py                    # 软土大深度外推（Lehane 2003，暂未编正式图号）
python 3_apply/all_sites_cpt_pile.py                          # 汇总  3×3：分土性逐场地偏差柱状 + 本文 1:1（砂/黏）+ 分土性汇总（T&L2025 不参与）
```

`1_analysis/literature/bd2018_kernel_shape.py`、`tl2025_vs_bd2018_kernel.py` 为对照核曲线的**中间调试脚本**，`bd2018_fig5_reproduction.py` 为 B&D2018 原文 Fig.5 的复现脚本（合成剖面正演-反演闭环，无需实测数据），输出到 `5_Output/00_convolution_method/`，不产出正式编号图件。正/反滤波函数保留在 `methods/m01_literature/bd2018.py`、`methods/m01_literature/tl2025.py`；B&D2018 核参数以论文为准（`z50_ref=4.0`）。

> 2026-10-22 清理：旧 λ 驱动核体系（ρ 敏感性、λ 敏感性/消融/标定、legacy 验证、旧口径工程应用）的 11 个脚本与全部图件已移出仓库，存档 `.workbuddy/trash_20261022_legacy/`（含原图逻辑文档），可随时取回。

> 2026-11-02 清理：`3_apply/` 中三个**口径不合用**的脚本移出，存档 `.workbuddy/trash_20261102_redundant/`：
> `dataset_summary.py`（汇总数据集不全，缺 Bittar2022 / Lehane2003 / Kou2018 等，1:1 图会误导）、
> `predict_qp.py`（T&L2025 场地四核版，已被 `sand_tl2025_cpt_pile.py` 的同场地六方法 2×2 覆盖）、
> `plot_qp_profile.py`（Duffy2024 逐桩剖面，已被 `sand_duffy2024_cpt_pile.py` 同场地三桩覆盖）。
> 连带产物 `Fig_dataset_summary.svg`、`Fig15_65mm_100mm_prediction.svg`、`Dataset_summary_metrics.csv` 一并移入同一目录（未删除）。

---

## 5. 输出与图件编号

图件统一输出到 `5_Output/`，按研究叙事分阶段建目录（2026-10-22 清理后仅保留下列内容）：

| 目录 | 内容 | 图件文件 |
|---|---|---|
| `00_convolution_method` | 卷积方法与反滤波的中间底稿（探索、调试用，不计入正式编号） | 无编号：B&D 核曲线、qc 反演 |
| `01_literature_classification` | 用于土分类/机理说明的文献方法复现 | Fig01 ~ Fig04 |
| `02_proposed_kernel` | 本文 Boussinesq 核形状（a = D/2 恒定）+ 窗口变化律 + 参数响应 + Mindlin 论证图 | 7 张：Fig_prop_kernel_shape、Fig_prop_kernel_window、Fig_prop_window_law_sand、Fig_prop_window_law_clay、Fig_prop_window_param_sand、Fig_prop_window_param_clay、Fig_prop_kernel_mindlin（原 Fig_prop_window_schematic 2026-11-20 撤除，由 Mindlin 论证图顶替图 3-3） |
| `03_engineering_application` | 单场地 qp 预测对比（本文方法 vs 五文献方法，正式口径） | Fig_clay_zhang2020_cpt_pile、Fig_sand_tl2025_cpt_pile、Fig_clay_lehane1994_cpt_pile、Fig_clay_kou2018_cpt_pile、Fig_sand_bittar2022_cpt_pile、Fig_clay_lehane2003_cpt_pile；汇总：Fig_all_sites_method_metrics、Fig_soil_group_summary（原 Fig_sand_duffy2024_cpt_pile_profiles / error 两张 2026-11-20 撤除，结果并入汇总图） |
| `04_ablation` | 参数响应与消融实验图（脚本 `4_ablation/` 与 `1_analysis/proposed/prop_window_param_*`） | Fig_prop_ablation_study、Fig_prop_ablation_tl2025、Fig_prop_window_centrifuge_kim2016（2026-12-11 编号重排：原 05→03、06→04） |

当前 `5_Output/` 下共 **21 张 SVG**：不计号底稿 3 张、文献复现 4 张（图 1–4）、本文核 5 张（大纲图 3-1~3-3）、工程应用 9 张。原 `04_calibration_validation` 锥尺度验证 3 张为旧 η/χ 体系历史存档（脚本已随 `a69a94e` 删除），2026-12-11 经确认删除。编号暂定、整章重排时统一。图件编号、场地信息与现行公式索引见：

- `doc/ch3_outline.md`（大纲 v7：现行方法体系、图件总表、逐图编号与待补清单）
- `doc/ch3_s2_derivation.md`（现行方法公式链、图 3-1~3-3 对照）
- `doc/ch3_s2_parameter_analysis.md`（3.3 参数口径与现行合并指标）
- `doc/data_info.md`（七个场地的桩型 / 桩径 / 深度范围 / 场地位置 / 文献唯一清单）

单场地与汇总图均已落地；余下待办见 `ch3_outline.md` §4 与 `data_info.md` §5。
> 旧 χ/η/Prandtl 体系的 `ch3_figure_logic.md` / `.html` 已于 2026-11-12 移出 `doc/`
> （归档于 `.workbuddy/trash_20261112_figure_logic/`，git 历史亦可恢复），不再维护、不得誊写。
> 2026-11-12 清理：旧图 `Fig_sand_zhang2020_cpt_pile_phi_inversion.svg`（Zhang2020 砂土口径 φ′ 反演，
> 已随黏土口径改造作废）移出 `5_Output/03_engineering_application/`，归档 `.workbuddy/trash_20261112_zhang/`；
> 现行 Zhang2020 图为 `Fig_clay_zhang2020_cpt_pile.svg`（图 3-7），图件总数由 25 改为 24。
> 2026-11-12 命名：该极密实砂场地按文献 Duffy K.J. et al. (2024), JGGE 150(6): 04024043
> 统一标识为 `Duffy2024`（脚本、两张图、指标 CSV 与全库场地标签同步）；
> 地名「荷兰鹿特丹港 Amaliahaven」与数据目录 `0_Data/amaliahaven/` 沿用原名。
> 剖面图 3-8 改为沿整条 CPT 深度 0–45 m 扫描（MIN_COV 门槛不变，浅部/端部自然中断）。

---

## 6. 数据说明

| 路径 | 内容 |
|---|---|
| `0_Data/T&L2025/`（含 README） | T&L2025 = Tian & Lehane (2025), *CGJ* 62: 1–17，澳大利亚珀斯 Forrestdale **层状砂**；`qc_raw.xlsx`（136 点，z 3.006–5.462 m）+ 65 / 100 mm 双桩径实测 qp（92 / 66 点）。**演示场地，不进汇总统计**；列定义与口径见该目录 README |
| `0_Data/Lehane_1994/Lehane1994.xlsx` | Lehane & Jardine (1994) 苏格兰 Bothkennar **软海相黏土**场地 `qt`、`u2`、`su` 与实测 `qb`（D = 0.102 m 闭口模型桩） |
| `0_Data/2020_zhang/data.xlsx` | Zhang (2020) 东营粉土/粉质黏土场地算例：`qc` 剖面 + 逐桩贯入记录 P1/P2/P3（**验证只取 P3**；59 点合成 qp 列已停用） |
| `0_Data/amaliahaven/` | Duffy et al. (2024) 极密实砂场地（荷兰鹿特丹港 Amaliahaven）：`pile-details.csv` + 桩位 GEF-CPT + FBG 荷载传递；三根 `driven_precast` 桩 P02/P09/P10（**误差图只取 P02/P09**）。4TU.ResearchData 数据集体量大，已在 `.gitignore` 排除，需另行下载 |
| `0_Data/Kou2018/Kou2018_Fig10.mat` | Kou (2018) 中国杭州海相黏土场地：`qc` 剖面（127 点）+ 两试桩实测 `qp` 各 5 点（开口 PHC 管桩，外径 D = 0.40 m） |
| `0_Data/Bittar2022/Bittar2022_Fig3.mat` | Bittar (2022) 澳大利亚珀斯 UWA Shenton Park 风积砂模型桩：`qc` 剖面（67 点）+ 实测 `qp` 连续记录 55 点（D = 65 mm） |
| `0_Data/Lehane2003/Lehane2003_Fig.mat` | Lehane (2003) Perth 冲积软土：`qc` 剖面（252 点）+ 实测 `qp` 连续记录 102 点（0.35 m 方桩，D = 0.395 m） |
| `2_literature/begemann/Begemann.xlsx` | Begemann (1969) `fs–qc` 图解数据 |
| `2_literature/uwa05/UWA-05.xlsx` | UWA-05 砂土 `δf′–d50` 关系数据 |
---

## 7. 代码约定

1. **单一真相源**：任何核函数、公式只能定义在 `methods/` 内，分析脚本一律 `import`，禁止重复实现。现行方法改一处即可：`methods/m02_proposed/prop_kernel.py`（权重 / 卷积 / α）或 `methods/m02_proposed/prop_window.py`（窗口，唯一真相源）。
2. **路径**：读写文件统一走 `paths.data(...)` / `paths.output(...)`，不写死相对路径。
3. **备份**：迭代大改动前保留 `*_backup_YYYYMMDD.py` 副本；确认新版稳定后应删除备份，避免与正式脚本混淆。
4. **输出不入库**：`5_Output/`、`__pycache__/`、`.idea/` 已在 `.gitignore` 中排除，图件可由脚本随时重新生成。
5. **绘图风格**：字体、刻度、线宽、图例位置全部由 `methods/m00_format/plot_style.py` 接管，脚本内不做个性化设置。
6. **命名**：每个目录一套固定规则，新增文件照办——
   - `methods/`：本文方案组件统一 `prop_` 前缀（`prop_kernel` / `prop_window` / `prop_phi_cpt`；旧 `prop_prandtl` 随 χ/η 体系删除），文献方法用 `bd2018` / `tl2025` / `begemann`；不与 `3_apply` 的土性前缀混用。
   - `3_apply/`：`<土性>_<来源>_cpt[_pile]`（砂土 `sand` / 黏土 `clay` / 无记录 `other`；无桩端数据省略 `_pile`）。
   - `4_ablation/`：`prop_<主题>.py`（2026-11-19 定，消融与窗口实证脚本；原锥尺度验证已随 a69a94e 删除，参数响应两脚本移 `1_analysis/`）。
   - `1_analysis/`：`<方法归属>_<主题>.py`（`prop_` 本文、`bd2018_` / `tl2025_` 文献、跨方法对比用 `A_vs_B_`），不加 `plot_` / `reproduce_` 动词前缀（本目录全是绘图脚本，前缀无信息量）。
   - `doc/`：按**文件性质**分三类前缀——`ch<N>_` 与论文正文对应的配套文档（`ch3_outline`、`ch3_intro_avg_methods`、`ch3_s2_derivation`、`ch3_s2_parameter_analysis`）、`note_` 自撰口径备忘与索引、`ref_<作者年份>_<主题>` 外部文献原文；如同时产出 `.html`，须与 `.md` 同 stem（当前 `doc/` 仅保留 Markdown）。**例外**：`data_info.md` 为 2026-11-12 按用户指定命名的场地数据清单，不带前缀。
   - **正式编号图件名 = `Fig_` + 脚本名**；`5_Output/00_convolution_method/` 为不计号底稿，其图件名不受此约束。
