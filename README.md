# 第三章代码 · CPTu 锥尖阻力卷积预测桩端阻力

本仓库是大论文**第三章**的配套代码，实现一套以 CPTu 实测锥尖阻力剖面 `qc(z)` 为输入、通过**Boussinesq 弹性加权平均**预测打入桩桩端阻力 `qp` 的方法，并完成文献对照、标定验证与工程应用的图件。

方法的核心是把传统"在桩端上下取一段 `qc` 求平均"的经验做法，替换为带力学依据的连续加权平均（2026-10-22 重构）：

```
qp(z_tip) = α · ∫ qc(z)·w(z − z_tip) dz / ∫ w(z − z_tip) dz
```

其中权重 `w` 取 **Boussinesq 圆盘载荷轴线应力解**，尺度为**桩径 D**（不是锥径 d_c）；`α` 为文献折减系数。
旧版"由层间强度比 ρ 逐点驱动核形状"的方案已整体移出仓库，存档 `.workbuddy/trash_20261022_legacy/`。

---

## 1. 环境依赖

Python **3.9 及以上**（本仓库在 Python 3.9.12 + Anaconda 下实测通过）。

| 包 | 实测版本 | 在本项目中的作用 |
|---|---|---|
| `numpy` | 1.26.4 | 数组运算、`trapz` 梯形积分（已兼容 numpy ≥ 2.0 的 `trapezoid` 改名） |
| `pandas` | 1.4.2 | 读取 `0Data/*.xlsx`、线性插值补缺与前后填充 |
| `matplotlib` | 3.9.4 | 全部图件绘制，统一输出 SVG（300 dpi） |
| `scipy` | 1.11.3 | `savgol_filter` Savitzky-Golay 平滑，抑制 `qc` 毛刺 |
| `openpyxl` | 3.0.9 | `pandas.read_excel` 解析 `.xlsx` 的底层引擎，**必需**（未直接 import） |

安装（建议锁版本以复现论文图件）：

```bash
pip install numpy==1.26.4 pandas==1.4.2 matplotlib==3.9.4 scipy==1.11.3 openpyxl==3.0.9
```

若只求跑通、不追求逐像素复现，可直接 `pip install numpy pandas matplotlib scipy openpyxl`。

> 字体说明：图件按论文排版要求使用 **Times New Roman**（英文/数字）+ **SimSun 宋体**（中文），由 `methods/plot_style.py` 统一强制。缺字体会出现方框（豆腐块）警告，但不影响代码运行。

---

## 2. 目录结构

```
Code/
├─ 0Data/                    原始数据（qc 剖面、qp 实测、文献验证数据）
│   └─ generated/            脚本生成的数据文件（几何参数表、验证指标 CSV，见其 README）
├─ 1_method/                 阶段②：核形状对比（正/反滤波函数在 methods/）
├─ 2Output/                  图件输出（按五阶段编号分目录，不入版本控制）
├─ 3_apply/                  阶段⑤：qp 预测与工程案例
├─ 4_literature/             阶段①：文献方法复现（Unicone / Begemann / UWA-05 / Hammer 2022）
├─ 5_parameter_analysis/     阶段③④：标定与验证（当前仅 Boussinesq 基线验证）
├─ 6_doc/                    文档与文献（正文配套、data_info.md 场地清单、口径备忘、文献原文）
├─ methods/                  ★ 核心算法库，公式的唯一真相源
├─ paths.py                  统一管理 0Data / 2Output 路径，脚本内不写死相对路径
└─ README.md
```

### `methods/` 各模块职责

**本文方案的三个组件**统一加 `prop_` 前缀（2026-11-02 改名），组成一条链
`q_c → φ′(prop_phi_cpt) → χ/几何(prop_prandtl) → 核(prop_kernel) → q_p`：

| 模块 | 职责 |
|---|---|
| `prop_kernel.py` | **本文方法主体**：Boussinesq 弹性加权核 `w(ξ)`、`a_eff/a_s/d_d/d_s`、`qc_avg` / `predict_qp` / `scan_qp` / `predict_qp_profile` |
| `prop_prandtl.py` | Prandtl 对数螺旋破坏机构几何，`d_d^P(φ)`、`a_eff(φ)`、`χ(φ)` 的唯一真相源 |
| `prop_phi_cpt.py` | Kulhawy–Mayne 由 `q_c` 反演 `φ′`，给核提供尺度因子 `χ` 的土性输入（`chi_profile` / `chi_interpolator`） |
| `bd2018.py` | Boulanger & DeJong (2018) 核 + 正向/迭代反向滤波（对照基准） |
| `tl2025.py` | Tian & Lehane (2025) 核 + 正向/迭代反向滤波（对照基准） |
| `begemann.py` | Begemann (1969) 硬边界截断核（对照基准） |
| `utils.py` | 数据平滑、`get_weights` 权重分配、`predict_qp` 多方法预测引擎、`DC_STANDARD` |
| `plot_style.py` | 全局绘图格式（字体、刻度、线宽、图例、保存） |

---

## 3. 核心方法（公式链，【历史存档】2026-10-22 重构版）

> ⚠ 本节为已废弃的 χ/η/Prandtl 体系存档（2026-11-10 起作废，不得誊写）。
> 现行体系：Boussinesq 权重（a = D/2，与土性无关）+ 小孔扩张窗口
> （砂 Yang 2006 / 黏 Mo & Yu 2017）+ 分土性 α；公式与常数见
> `6_doc/ch3_s2_derivation.md`、`6_doc/ch3_s2_parameter_analysis.md`，
> 场地信息见 `6_doc/data_info.md`。现行代码真相源为
> `methods/prop_kernel.py`（权重 / 卷积 / α）与 `methods/prop_window.py`（窗口）。

旧体系公式的实现曾在 `methods/prop_kernel.py`。

**定位**：本文是 qp 预测方法，不承担薄层分辨。链条为
`实测 qc --正向加权平均（桩径 D 尺度）--> q_c,avg --×α--> qp`。

| 步骤 | 表达式 |
|---|---|
| 一级尺度（Prandtl 锚定） | `a_eff = χ·D/2`（下侧）；`a_s = η·a_eff`（上侧）。`a_eff(φ) ≡ d_d^P(φ)/ξ_max`，`χ = a_eff(φ)/a_eff(30°)`；φ=30° 锚定 `a_eff = D/2`，`ξ_max = 3.17` |
| 影响距离（派生，字母对称） | 下侧**发展距离** `d_d = ξ_max·a_eff = 1.585·χ·D`（数值上就是 Prandtl 破坏区深度）；上侧**感知距离** `d_s = η·d_d` |
| Boussinesq 核（分段） | 下侧 `z ≥ z_tip`：`w = 1 − [(z−z_tip)² / ((z−z_tip)² + (d_d/ξ_max)²)]^1.5`；上侧 `z < z_tip`：`w = 1 − [(z_tip−z)² / ((z_tip−z)² + (d_s/ξ_max)²)]^1.5` |
| 截断 | `z_tip − d_s ≤ z ≤ z_tip + d_d`（窗口端点就是两个距离本身）。圆盘半径属另一层级：`a_eff = d_d/ξ_max = χ·D/2`、`a_s = d_s/ξ_max = η·χ·D/2`，与距离恒差 `ξ_max = 3.17` 倍 |
| 加权平均 | `q_c,avg = Σ w·qc / Σ w`（窗口内 trapz 积分） |
| 折减 | `qp = α·q_c,avg`，`α = 0.70`（NEN 9997-1 打入桩） |

参数（全部有物理来源，无自由拟合指数）：

| 参数 | 含义 | 取值 | 来源 |
|---|---|---|---|
| `χ` | 尺度因子，基线 1.0 | 区间 [0.85, 1.48]（φ 25–40°） | Prandtl 机构几何（`methods/prop_prandtl.py`）：χ = a_eff(φ)/a_eff(30°) = d_d^P(φ)/d_d^P(30°)（深度比≡半径比），a_eff(30°)=D/2、d_d^P(30°)=1.59D；φ=25/35/40° → 0.85/1.20/1.48 |
| `η` | 上/下侧（感知/发展）距离比 | **固定 1.0**（非拟合值） | 桩端上方为侧阻耦合（荷载传递），无解析解，故感知距离写成 `d_s = η·d_d`；取 1 由**线性保持性**确定：核为归一化加权平均，一阶矩 `μ₁ = 0.2603(1−η)D`，均匀线性剖面上 `δ = 0 ⟺ η = 1`（Randolph 2004 实证 δ=+0.04%、RMSE 1.50 kPa），且桩端尺度上该参数不可辨识。Hammer (2022) 的 d_s/d_d 是**锥尺度**薄层过渡量，照搬会给出黏土 ≈1/6 并被该数据排除（数值口径见 `6_doc/note_thin_layer_distance.md` §3.2） |
| `ξ_max` | 距离 / 半径之比 | 固定 3.17 | 由锚定 a_eff(30°)=D/2 确定：ξ_max ≡ 2·d_d^P(30°)/D = d_d/a_eff，与 φ 无关 |
| `α` | 端阻折减 | 0.70 | NEN 9997-1 |

关键性质：核**不含 ρ**（w 与被卷积信号无关 ⇒ 层内线性算子）；k₂ 强度修正项已删除（归一化卷积中属双重计数）；与 B&D2018 的区别是**正向**使用（取代表值）而非反向（反卷积识别薄层）。

---

## 4. 运行方式

在仓库根目录执行（脚本已自行处理 `sys.path`，但输出路径以 `Code/` 为基准，故建议在根目录运行）：

```bash
python 4_literature/unicone/unicone.py                       # 图 1
python 4_literature/begemann/begemann.py                     # 图 2
python 4_literature/uwa05/uwa05.py                           # 图 3
python 4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py   # 图 4

python 1_method/prop_kernel_shape.py                    # 图 3-1  本文核形状（Boussinesq 权重 + 窗口截断）
python 1_method/prop_window_law.py                           # 图 3-2  窗口随土性的变化律（砂 Yang / 黏 Mo & Yu）
python 1_method/prop_window_schematic.py                     # 图 3-3  小孔扩张机构与窗口几何示意
python 3_apply/clay_zhang2020_cpt_pile.py                     # 图 6    Zhang 2020（东营粉土）黏土口径逐桩验证

python 3_apply/other_tl2025_cpt_pile.py                       # 图 8  T&L2025 六方法曲线对比 + 1:1 对数（双桩径 2×2）
python 3_apply/clay_lehane1994_cpt_pile.py                    # 图 9  Lehane 1994 六方法曲线对比 + 1:1 对数
python 3_apply/sand_amaliahaven_cpt_pile.py                   # 图 10 Amaliahaven 剖面三桩 / 误差两桩 1:1 + RMSE 柱状
python 3_apply/clay_kou2018_cpt_pile.py                       # 黏土边界检验（Kou 2018，暂未编正式图号）
python 3_apply/sand_bittar2022_cpt_pile.py                    # 砂土缩尺检验（Bittar 2022，暂未编正式图号）
python 3_apply/clay_lehane2003_cpt_pile.py                    # 软土大深度外推（Lehane 2003，暂未编正式图号）
python 3_apply/all_sites_cpt_pile.py                          # 汇总  3×3：分土性逐场地偏差柱状 + 本文 1:1（砂/黏）+ 分土性汇总（T&L2025 不参与）
```

`1_method/bd2018_kernel_shape.py`、`tl2025_vs_bd2018_kernel.py` 为对照核曲线的**中间调试脚本**，`bd2018_fig5_reproduction.py` 为 B&D2018 原文 Fig.5 的复现脚本（合成剖面正演-反演闭环，无需实测数据），输出到 `2Output/00_卷积方法/`，不产出正式编号图件。正/反滤波函数保留在 `methods/bd2018.py`、`methods/tl2025.py`；B&D2018 核参数以论文为准（`z50_ref=4.0`）。

> 2026-10-22 清理：旧 λ 驱动核体系（ρ 敏感性、λ 敏感性/消融/标定、legacy 验证、旧口径工程应用）的 11 个脚本与全部图件已移出仓库，存档 `.workbuddy/trash_20261022_legacy/`（含原图逻辑文档），可随时取回。

> 2026-11-02 清理：`3_apply/` 中三个**口径不合用**的脚本移出，存档 `.workbuddy/trash_20261102_redundant/`：
> `dataset_summary.py`（汇总数据集不全，缺 Bittar2022 / Lehane2003 / Kou2018 等，1:1 图会误导）、
> `predict_qp.py`（T&L2025 场地四核版，已被 `other_tl2025_cpt_pile.py` 的同场地六方法 2×2 覆盖）、
> `plot_qp_profile.py`（Amaliahaven 逐桩剖面，已被 `sand_amaliahaven_cpt_pile.py` 同场地三桩覆盖）。
> 连带产物 `Fig_dataset_summary.svg`、`Fig15_65mm_100mm_prediction.svg`、`Dataset_summary_metrics.csv` 一并移入同一目录（未删除）。

---

## 5. 输出与图件编号

图件统一输出到 `2Output/`，按研究叙事分阶段建目录（2026-10-22 清理后仅保留下列内容）：

| 目录 | 内容 | 图件文件 |
|---|---|---|
| `00_卷积方法` | 卷积方法与反滤波的中间底稿（探索、调试用，不计入正式编号） | 无编号：B&D 核曲线、qc 反演 |
| `01_文献分类` | 用于土分类/机理说明的文献方法复现 | Fig01 ~ Fig04 |
| `02_本文卷积核` | 本文 Boussinesq 核形状（a = D/2 恒定）+ 窗口变化律 + 小孔扩张机构示意 | 5 张：Fig_prop_kernel_shape、Fig_prop_kernel_window、Fig_prop_window_law_sand、Fig_prop_window_law_clay、Fig_prop_window_schematic |
| `04_标定与验证` | 锥/离心机尺度验证：核形状演示、线性保持性、自适应窗口 | Fig_clay_randolph2004_cpt、Fig_clay_randolph2004_cpt_linearity、Fig_sand_kim2016_cpt（⚠ 对应 `5_parameter_analysis/` 脚本已随 `a69a94e` 删除，三图为历史存档、无脚本可重跑） |
| `05_工程应用` | 单场地 qp 预测对比（本文方法 vs 五文献方法，正式口径） | 图 6：Fig_clay_zhang2020_cpt_pile；单场地：Fig_other_tl2025_cpt_pile、Fig_clay_lehane1994_cpt_pile、Fig_sand_amaliahaven_cpt_pile_profiles、Fig_sand_amaliahaven_cpt_pile_error、Fig_clay_kou2018_cpt_pile、Fig_sand_bittar2022_cpt_pile、Fig_clay_lehane2003_cpt_pile、汇总：Fig_all_sites_cpt_pile |

当前 `2Output/` 下共 **25 张 SVG**：不计号底稿 3 张、文献复现 4 张（图 1–4）、本文核 5 张（大纲图 3-1~3-3）、锥尺度验证 3 张、工程应用 10 张（9 张现行 + 1 张已作废待归档的 `Fig_sand_zhang2020_cpt_pile_phi_inversion.svg`）。编号暂定、整章重排时统一。图件编号、场地信息与现行公式索引见：

- `6_doc/ch3_outline.md`（大纲 v7：现行方法体系、图件总表、逐图编号与待补清单）
- `6_doc/ch3_s2_derivation.md`（现行方法公式链、图 3-1~3-3 对照）
- `6_doc/ch3_s2_parameter_analysis.md`（3.3 参数口径与现行合并指标）
- `6_doc/data_info.md`（七个场地的桩型 / 桩径 / 深度范围 / 场地位置 / 文献唯一清单）

单场地与汇总图均已落地；余下待办见 `ch3_outline.md` §4 与 `data_info.md` §5。
> 旧 χ/η/Prandtl 体系的 `ch3_figure_logic.md` / `.html` 已于 2026-11-12 移出 `6_doc/`
> （归档于 `.workbuddy/trash_20261112_figure_logic/`，git 历史亦可恢复），不再维护、不得誊写。

---

## 6. 数据说明

| 路径 | 内容 |
|---|---|
| `0Data/T&L2025/qc_raw.xlsx` | T&L2025 算例 CPTu 锥尖阻力剖面 `depth_m` / `qc_MPa`（**来源未记录**，仅供管线调试，不作论文数据依据） |
| `0Data/T&L2025/qp_65mm_raw.xlsx`、`qp_100mm_raw.xlsx` | T&L2025 65 mm / 100 mm 双桩径桩端阻力实测 |
| `0Data/Lehane_1994/Lehane1994.xlsx` | Lehane & Jardine (1994) 苏格兰 Bothkennar **软海相黏土**场地 `qt`、`u2`、`su` 与实测 `qb`（D = 0.102 m 闭口模型桩） |
| `0Data/2020_zhang/data.xlsx` | Zhang (2020) 东营粉土/粉质黏土场地算例：`qc` 剖面 + 逐桩贯入记录 P1/P2/P3（**验证只取 P3**；59 点合成 qp 列已停用） |
| `0Data/Kou2018/Kou2018_Fig10.mat` | Kou (2018) 中国杭州海相黏土场地：`qc` 剖面（127 点）+ 两试桩实测 `qp` 各 5 点（开口 PHC 管桩，外径 D = 0.40 m） |
| `0Data/Bittar2022/Bittar2022_Fig3.mat` | Bittar (2022) 澳大利亚珀斯 UWA Shenton Park 风积砂模型桩：`qc` 剖面（67 点）+ 实测 `qp` 连续记录 55 点（D = 65 mm） |
| `0Data/Lehane2003/Lehane2003_Fig.mat` | Lehane (2003) Perth 冲积软土：`qc` 剖面（252 点）+ 实测 `qp` 连续记录 102 点（0.35 m 方桩，D = 0.395 m） |
| `4_literature/begemann/Begemann.xlsx` | Begemann (1969) `fs–qc` 图解数据 |
| `4_literature/uwa05/UWA-05.xlsx` | UWA-05 砂土 `δf′–d50` 关系数据 |
---

## 7. 代码约定

1. **单一真相源**：任何核函数、公式只能定义在 `methods/` 内，分析脚本一律 `import`，禁止重复实现。现行方法改一处即可：`methods/prop_kernel.py`（权重 / 卷积 / α）或 `methods/prop_window.py`（窗口，唯一真相源）。
2. **路径**：读写文件统一走 `paths.data(...)` / `paths.output(...)`，不写死相对路径。
3. **备份**：迭代大改动前保留 `*_backup_YYYYMMDD.py` 副本；确认新版稳定后应删除备份，避免与正式脚本混淆。
4. **输出不入库**：`2Output/`、`__pycache__/`、`.idea/` 已在 `.gitignore` 中排除，图件可由脚本随时重新生成。
5. **绘图风格**：字体、刻度、线宽、图例位置全部由 `methods/plot_style.py` 接管，脚本内不做个性化设置。
6. **命名**：每个目录一套固定规则，新增文件照办——
   - `methods/`：本文方案组件统一 `prop_` 前缀（`prop_kernel` / `prop_window` / `prop_phi_cpt`；旧 `prop_prandtl` 随 χ/η 体系删除），文献方法用 `bd2018` / `tl2025` / `begemann`；不与 `3_apply` 的土性前缀混用。
   - `3_apply/`：`<土性>_<来源>_cpt[_pile]`（砂土 `sand` / 黏土 `clay` / 无记录 `other`；无桩端数据省略 `_pile`）。
   - `5_parameter_analysis/`：同上命名，但只放**无桩端**的锥尺度验证。
   - `1_method/`：`<方法归属>_<主题>.py`（`prop_` 本文、`bd2018_` / `tl2025_` 文献、跨方法对比用 `A_vs_B_`），不加 `plot_` / `reproduce_` 动词前缀（本目录全是绘图脚本，前缀无信息量）。
   - `6_doc/`：按**文件性质**分三类前缀——`ch<N>_` 与论文正文对应的配套文档（`ch3_outline`、`ch3_intro_avg_methods`、`ch3_s2_derivation`、`ch3_s2_parameter_analysis`）、`note_` 自撰口径备忘与索引、`ref_<作者年份>_<主题>` 外部文献原文；如同时产出 `.html`，须与 `.md` 同 stem（当前 `6_doc/` 仅保留 Markdown）。**例外**：`data_info.md` 为 2026-11-12 按用户指定命名的场地数据清单，不带前缀。
   - **正式编号图件名 = `Fig_` + 脚本名**；`2Output/00_卷积方法/` 为不计号底稿，其图件名不受此约束。
