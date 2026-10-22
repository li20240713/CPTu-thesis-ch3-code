# 第三章代码 · CPTu 锥尖阻力卷积预测桩端阻力

本仓库是大论文**第三章**的配套代码，实现一套以 CPTu 实测锥尖阻力剖面 `qc(z)` 为输入、通过**非对称卷积核**预测打入桩桩端阻力 `qp` 的方法，并完成文献对照、参数敏感性、标定验证与工程应用的全部图件。

方法的核心是把传统"在桩端上下取一段 `qc` 求平均"的经验做法，替换为带物理约束的连续加权平均：

```
qp(z_tip) = ∫ qc(z) · w(z − z_tip) dz / ∫ w(z − z_tip) dz
```

其中卷积核 `w` 的形状由**层间比强度** `ρ = qc / qc_tip` 逐点驱动——强层使影响区向下（发展侧）展宽，弱层使之上（感知侧）展宽，均匀土自动退化为对称核。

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
├─ 1_method/                 阶段②：核形状对比（正/反滤波函数在 methods/）
├─ 2Output/                  图件输出（按五阶段编号分目录，不入版本控制）
├─ 3_apply/                  阶段⑤：qp 预测与工程案例
├─ 4_literature/             阶段①：文献方法复现（Unicone / Begemann / UWA-05 / Hammer 2022）
├─ 5_parameter_analysis/     阶段③④：敏感性、标定与验证
├─ 6_method_analysis/        方法说明文档（公式汇总、逻辑关系、图件索引）
├─ methods/                  ★ 核心算法库，公式的唯一真相源
├─ paths.py                  统一管理 0Data / 2Output 路径，脚本内不写死相对路径
└─ README.md
```

### `methods/` 各模块职责

| 模块 | 职责 |
|---|---|
| `proposed.py` | **本文方法**卷积核：ρ→λ→z₅₀→d₀→d_s/d_d→k₁→k₂→w 全链，含全部超参数常量 |
| `bd2018.py` | Boulanger & DeJong (2018) 核 + 正向/迭代反向滤波（对照基准） |
| `tl2025.py` | Tian & Lehane (2025) 核 + 正向/迭代反向滤波（对照基准） |
| `begemann.py` | Begemann (1969) 硬边界截断核（对照基准） |
| `utils.py` | 数据平滑、`get_weights` 权重分配、`predict_qp` 预测引擎、`DC_STANDARD` |
| `plot_style.py` | 全局绘图格式（字体、刻度、线宽、图例、保存） |

---

## 3. 核心方法（公式链）

所有公式的**唯一实现**在 `methods/proposed.py`，推导与符号表见 `6_method_analysis/proposed_method_formulas.md`。

| 步骤 | 表达式 |
|---|---|
| 归一化深度 | `z' = (z − z_tip) / d_c`，`d_c = 0.0357 m`（1 个锥径） |
| 比强度 | `ρ = qc(z) / qc_tip`，截断于 `[0.05, 20]` |
| 非对称系数 | `λ = A · tanh(B(ρ − 1))`，`A = 1.3`、`B = 1.0` |
| 特征长度 | `z50 = 2.0 + 7.5ρ / √(35 + (ρ − 4)²)` |
| 基础半宽 | `d0 = (z50 + 5.0) / 3.5` |
| 上/下半窗 | `d_s = d0(1 − bλ)`（桩尖以上）、`d_d = d0(1 + bλ)`（桩尖以下），`b = 0.5` |
| 几何核 | `k₁ = [1 / ((|z'|/d)³ + 1)]^2.5`，`d` 按 `z'` 符号取 `d_s` 或 `d_d` |
| 强度修正 | `k₂ = 2/(1+ρ²)`（ρ≥1，强层）；`k₂ = 1 + 2|lnρ|`（ρ<1，弱层） |
| 卷积核 | `w = k₁ · k₂`，三种归一化：`tip` / `integral` / `none` |

关键性质：`λ(1) = 0`（均匀土核对称）、`|λ| ≤ A`（天然有界，无 NaN）；`d_s`/`d_d` 的命名与 Hammer (2022) 的 sensing/developing distance 对齐，但公式为本方法独立定义。

---

## 4. 运行方式

在仓库根目录执行（脚本已自行处理 `sys.path`，但输出路径以 `Code/` 为基准，故建议在根目录运行）：

```bash
python 4_literature/unicone/unicone.py                       # 图 1
python 4_literature/begemann/begemann.py                     # 图 2
python 4_literature/uwa05/uwa05.py                           # 图 3
python 4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py   # 图 4

python 1_method/proposed_kernel_comparison.py                # 图 5  本文核 vs 三方案

python 5_parameter_analysis/rho_sensitivity.py               # 图 6、7
python 5_parameter_analysis/hyperparams_sensitivity.py       # 图 8

python 5_parameter_analysis/validate_lehane.py               # 图 9
python 5_parameter_analysis/lambda_calibration.py            # 图 10、11
python 5_parameter_analysis/validate_zhang.py                # 图 12

python 3_apply/predict_qp.py                                 # 图 13
python 3_apply/case_layered_soil.py                          # 图 14
python 3_apply/case_lehane.py                                # 图 15
```

`1_method/plot_bd2018_kernel.py`、`plot_tl2025_kernel.py` 为对照核曲线的**中间调试脚本**，`reproduce_bd2018.py` 为 B&D2018 原文 Fig.5 的复现脚本（合成剖面正演-反演闭环，无需实测数据），输出到 `2Output/00_卷积方法/`，不产出正式编号图件。正/反滤波函数保留在 `methods/bd2018.py`、`methods/tl2025.py`；B&D2018 核参数以论文为准（`z50_ref=4.0`）。

---

## 5. 输出与图件编号

图件统一输出到 `2Output/`，按研究叙事分五个阶段建目录：

| 目录 | 内容 | 图件文件 |
|---|---|---|
| `00_卷积方法` | 卷积方法与反滤波的中间底稿（探索、调试用，不计入正式编号） | 无编号：B&D 核曲线、qc 反演 |
| `01_文献分类` | 用于土分类/机理说明的文献方法复现 | Fig01 ~ Fig04 |
| `02_本文卷积核` | 本文核与三种经典核的形状对比 | Fig05 |
| `03_参数敏感性` | ρ 与超参数 A/B 对核形、`d_s/d_d` 的影响 | Fig07、Fig08、Fig10 |
| `04_标定与验证` | Lehane(1994)、Zhang(2020) 实测验证 + λ 标定 | Fig11 ~ Fig14 |
| `05_工程应用` | 双桩径 qp 预测、分层土界面案例 | Fig15、Fig16_17、Fig18 |

注意：**磁盘文件名**为 `Fig01 ~ Fig18`（历史原因缺 `Fig06`、`Fig09`）；论文中的**逻辑图序**已重排为**图 1 ~ 图 15**。两者的完整对照、逐图功能与公式索引见：

- `6_method_analysis/chapter3_figure_logic.md`（Markdown 版）
- `6_method_analysis/chapter3_figure_logic.html`（网页版，MathJax 渲染公式）

---

## 6. 数据说明

| 路径 | 内容 |
|---|---|
| `0Data/T&L2025/qc_raw.xlsx` | T&L2025 算例 CPTu 锥尖阻力剖面 `depth_m` / `qc_MPa`（**来源未记录**，仅供管线调试与图 13 演示，不作论文数据依据） |
| `0Data/T&L2025/qp_65mm_raw.xlsx`、`qp_100mm_raw.xlsx` | T&L2025 65 mm / 100 mm 双桩径桩端阻力实测 |
| `0Data/Lehane_1994/Lehane1994.xlsx` | Lehane (1994) **黏土**场地 `qt`、`u2`、`su` 与实测 `qb` |
| `0Data/2020_zhang/data.xlsx` | Zhang (2020) 变 `ρ` 桩端阻力算例 |
| `4_literature/begemann/Begemann.xlsx` | Begemann (1969) `fs–qc` 图解数据 |
| `4_literature/uwa05/UWA-05.xlsx` | UWA-05 砂土 `δf′–d50` 关系数据 |
---

## 7. 代码约定

1. **单一真相源**：任何核函数、公式只能定义在 `methods/` 内，分析脚本一律 `import`，禁止重复实现。修改方法只需改 `methods/proposed.py` 一处。
2. **路径**：读写文件统一走 `paths.data(...)` / `paths.output(...)`，不写死相对路径。
3. **备份**：迭代大改动前保留 `*_backup_YYYYMMDD.py` 副本；确认新版稳定后应删除备份，避免与正式脚本混淆。
4. **输出不入库**：`2Output/`、`__pycache__/`、`.idea/` 已在 `.gitignore` 中排除，图件可由脚本随时重新生成。
5. **绘图风格**：字体、刻度、线宽、图例位置全部由 `methods/plot_style.py` 接管，脚本内不做个性化设置。
