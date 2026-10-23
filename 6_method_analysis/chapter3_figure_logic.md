# 第三章图件 · 编号 / 功能 / 逻辑关系 / 代码来源

> 2026-10-22 方法重构版。旧 λ 驱动核体系（含 ρ 敏感性、λ 敏感性/消融/标定、legacy 验证图）
> 已整体移出仓库，存档于 `.workbuddy/trash_20261022_legacy/`。本文档只登记**当前仓库真实存在**的图件。

路径一律相对仓库根 `Code/` 书写；公式唯一真相源为 `methods/proposed.py`。

---

## 0. 本文方法（一句话 + 五步）

**一句话**：桩端阻力 = 桩端破坏区内 `qc` 按应力贡献加权平均后的代表值 × 折减系数。

```
实测 qc  --正向加权平均(桩径 D 尺度)-->  q_c,avg  --×α-->  qp
```

| 步骤 | 表达式 | 代码 |
|---|---|---|
| 1 影响尺度 | `a_eff = χ·D/2`（下侧）；`a_s = η·a_eff`（上侧） | `proposed.a_effective` |
| 2 权重 | `w(ξ) = 1 − [ξ²/(1+ξ²)]^1.5`，`ξ = \|z−z_tip\|/a` | `proposed.boussinesq_weight` |
| 3 截断 | `\|z−z_tip\| ≤ ξ_max·a`，`ξ_max = 3.17` | `proposed.kernel_extent` |
| 4 平均 | `q_c,avg = ∫ w·qc dz / ∫ w dz` | `proposed.qc_avg` |
| 5 折减 | `qp = α·q_c,avg`，`α = 0.70`（NEN 9997-1 打入桩） | `proposed.predict_qp` |

参数（4 个，全部有外部来源；实际可调仅 χ、η）：

| 参数 | 含义 | 取值 | 来源 |
|---|---|---|---|
| `χ` | 破坏区尺度因子 | 基线 1.0，区间 [0.85, 1.48]（φ 25–40°） | Prandtl 机构几何：χ = d_d(φ)/d_d(30°)，d_d(30°)=1.59D；φ=25/35/40° → 0.85/1.20/1.48 |
| `η` | 上/下侧尺度比 | 基线 1.0，待标定 | 上侧为侧阻耦合（荷载传递），无解析解；Hammer (2022) 的 d_s/d_d 为**锥尺度**量，只可借定性差异 |
| `ξ_max` | 截断位置 | 固定 3.17 | = d_d(30°)/a_eff，对 φ 不变；钝感 |
| `α` | 端阻折减 | 0.70 | NEN 9997-1 |

关键性质：**核不含 ρ**，w 与被卷积信号无关，故层内是线性算子；无拟合指数、无强度修正项。

---

## 1. 图件编号总表（当前 6 张）

| 图 | 文件 | 输出目录 | 代码 | 功能 |
|---|---|---|---|---|
| 图 1 | `Fig01_Unicone_classification.svg` | `01_文献分类/unicone` | `4_literature/unicone/unicone.py` | Unicone 法土分类图（Eslami & Fellenius 1997） |
| 图 2 | `Fig02_Begemann_fs-qc.svg` | `01_文献分类/begemann` | `4_literature/begemann/begemann.py` | Begemann (1969) fs–qc 图解法 + 折减系数 |
| 图 3 | `Fig03_UWA05_interface_friction.svg` | `01_文献分类/uwa05` | `4_literature/uwa05/uwa05.py` | UWA-05 砂土临界摩擦角 δf′–d50 关系 |
| 图 4 | `Fig04_Hammer_sensing_developing_distance.svg` | `01_文献分类/hammer_2022` | `4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py` | Hammer (2022) 感知/发展距离示意 |
| 图 5 | `Fig_Boussinesq_kernel.svg` | `02_本文卷积核` | `1_method/plot_boussinesq_kernel.py` | 本文核形状：(a) χ 尺度 (b) η 非对称 |
| 图 6 | `Fig_Boussinesq_Zhang_validation.svg` | `04_标定与验证` | `5_parameter_analysis/boussinesq_validation.py` | Zhang (2020) 基线验证 + χ/η 扫描 |

不计入正式编号的中间底稿（`2Output/00_卷积方法/`）：
`1_Fig_BD2018_engineering_kernel.svg`、`2_Fig_BD2018_reproduction.svg`（`1_method/plot_bd2018_kernel.py`、`reproduce_bd2018.py`）、
`Comparison_Kernel.svg`（`1_method/plot_tl2025_kernel.py`）。这些是 B&D2018 / T&L2025 对照核的调试曲线，属对照基准，不是本文方法。

---

## 2. 逐图说明

### 图 1 · Unicone 土分类图
- **功能**：按 `qc`、`fs`、`u2` 与 `Rf` 划分土类，为"哪一层该用哪套参数"提供分类依据。
- **要点**：本文的 χ、η 按土类取值的分类基础来自此处。

### 图 2 · Begemann fs–qc 图解法
- **功能**：`fs–qc` 图上按桩型（打入/钻孔）取折减系数，是"用 qc 换算承载力的经验传统"中最直接的一支。
- **要点**：说明折减系数 α 的历史来源；本文 α=0.70 取自 NEN 9997-1，同属这一传统。

### 图 3 · UWA-05 界面摩擦角
- **功能**：砂土桩-土界面摩擦角随 `d50` 与相对密实度变化。
- **要点**：为"桩端与锥尖破坏机制不同、需折减"提供机制侧证据。

### 图 4 · Hammer (2022) 感知/发展距离
- **功能**：锥尖在薄层中的 sensing（上）/developing（下）过渡距离示意。
- **要点（关键边界）**：该量是**锥尺度 d_c**、服务于**薄层识别**；砂近对称（2–3 d_c），黏上侧约 1 d_c、下侧 4–6 d_c。
  **不可直接移植到桩径 D 尺度的桩端核**，本文只借用"砂近对称、黏下侧更长"的定性机制，η 数值须在桩尺度自行标定。

### 图 5 · 本文卷积核形状
- **功能**：(a) χ=0.85/1.00/1.48 的尺度效应；(b) η=0.5/1.0/2.0 的上下非对称。
- **读数**：χ=1、D=0.4 m 时 `a_eff = 0.200 m`、窗口 ±0.840 m（±2.10 D）、半高宽 0.652 D、等效半宽 0.940 D。
- **逻辑**：这张图是"核尺度由桩径而非锥径决定"的直接证据——旧核半高宽约 0.14 D，相差约 5 倍。

### 图 6 · Zhang (2020) 基线验证
- **功能**：(a) `qc` 剖面 + 本文 `qp(z)` 扫描 + 实测点；(b) χ 扫描；(c) η 扫描。
- **基线（χ=η=1、α=0.70，59 点）**：RMSE = 1.02 MPa，bias = −0.17 MPa，R² = 0.378。
- **读数**：χ 从 0.85 到 1.48，RMSE 仅 1.02→1.00（不敏感）；η 扫描最优撞上界 3.0（在补偿 α），故 η 必须在 α 确定后标定。

---

## 3. 图间逻辑关系

```
图1 土分类 ─┐
图2 α 传统 ─┼─> 图5 本文核（χ、η 的定义与量级）─> 图6 基线验证（χ/η 敏感性）
图3 机制 ───┤
图4 锥尺度边界 ┘（说明为何不可直接搬用 d_s/d_d）
```

一句话：**图 1–4 立"为什么这样折减、尺度该多大"，图 5 给核，图 6 给误差。**

---

## 4. 代码索引（代码 → 图）

| 脚本 | 产出 |
|---|---|
| `4_literature/unicone/unicone.py` | 图 1 |
| `4_literature/begemann/begemann.py` | 图 2 |
| `4_literature/uwa05/uwa05.py` | 图 3 |
| `4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py` | 图 4 |
| `1_method/plot_boussinesq_kernel.py` | 图 5 |
| `5_parameter_analysis/boussinesq_validation.py` | 图 6 + `Boussinesq_Zhang_metrics.csv` |
| `1_method/plot_bd2018_kernel.py`、`plot_tl2025_kernel.py`、`reproduce_bd2018.py` | `00_卷积方法/` 中间底稿 |

核心算法库（非单独成图）：`methods/proposed.py`（本文核与预测）、`methods/utils.py`（`get_weights` 多方法分发）、
`methods/{bd2018,tl2025,begemann}.py`（对照滤波）、`methods/{koppejan,lcpc,de_border,de_beer}.py`（传统桩端平均技术）、
`methods/plot_style.py`（绘图格式）。

---

## 5. 待补图件（新框架尚未落地的部分）

| 待补项 | 需要的图 | 阻塞原因 |
|---|---|---|
| 六方法对比（koppejan / lcpc / de_beer / de_border / 本文 / T&L2025） | 分场地误差柱状图 + 1:1 散点 | 尚未落成正式脚本；各方法需配原文献 α，de_beer 不乘 α |
| η 标定 | η–NRMSE 曲线（分土类） | 需先定 α；η 与 α 强耦合 |

已落地（2026-10-22 补）：

- **χ(φ) 关系图** `Fig_chi_phi.svg`（`1_method/plot_chi_phi.py`）：χ = d_d(φ)/d_d(30°)，
  几何单一真相源 `methods/prandtl.py`。原硬编码四点表因重复计入楔形深 h 已废弃，
  **图中不再画其对照线**（2026-10-22 删）；变量字母一律斜体（mathtext，中文走 SimSun）。
  (b) 2026-10-23 改版：不再画横向延伸 L/D（核只沿深度加权，横向尺寸与 1D 卷积无关），
  改画**上/下作用范围**——纵轴为距桩端的距离（向下为正，0=桩端），
  下侧发展距离 d_d/D（= ξ_max·a_eff，理论）与上侧感知距离 η·d_d/D（η=1 基线，
  η∈[0.5,1.5] 仅为待标定示意带）。
  数据表 → `0Data/generated/method_geometry/chi_phi_table.csv`。
- **多数据集对比** `Fig_dataset_comparison.svg`（`5_parameter_analysis/dataset_comparison.py`）：
  T&L2025 双桩径 / Lehane 1994 / Amaliahaven（P02/P09/P10）+ Zhang 2020 的 1:1 散点与指标表。
  Amaliahaven 三桩预测偏差 −1.8% / +6.8% / +3.6%；Lehane 受采样间距限制（插值后评估）偏低约 40%。

---

## 6. 变更记录

- **2026-10-22**：方法重构为 Boussinesq 弹性加权（桩径 D 尺度）。移除旧 λ 驱动核及其全部图件：
  `Fig05_Proposed_kernel_comparison`、`Fig07/Fig08/Fig10`（ρ 与超参敏感性）、
  `Fig09a/b/c`（λ 效应、深度敏感带、消融）、`Fig11~Fig14`（legacy 验证与 λ 标定）、
  `Fig15~Fig21`（旧口径工程应用）。对应脚本 11 个一并移出，存档 `.workbuddy/trash_20261022_legacy/`。
- **2026-10-22（晚）**：① 脚本生成的数据文件统一迁入 `0Data/generated/<主题>/`
  （method_geometry / validation / application，经 `paths.generated()`，与来源数据分开）；
  ② `Fig_chi_phi.svg` 版式修订：变量字母改斜体、删除旧四点表对照线、
  图例/公式避让面板标号 (a)(b)。
