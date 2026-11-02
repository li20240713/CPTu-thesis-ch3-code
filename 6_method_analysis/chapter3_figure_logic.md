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
| 1 影响尺度 | **一级量**（Prandtl 锚定）：`a_eff = χ·D/2`（下侧）、`a_s = η·a_eff`（上侧），其中 `a_eff(φ) = d_d^P(φ)/ξ_max`、`χ = a_eff(φ)/a_eff(30°)`，φ=30° 锚定 `a_eff = D/2`。**派生距离（字母对称）**：下侧发展距离 `d_d = ξ_max·a_eff = 1.585·χ·D`、上侧感知距离 `d_s = η·d_d` | `prandtl.a_eff_from_phi` / `proposed.a_effective` / `d_developing` / `d_sensing` |
| 2 权重（分段） | 下侧 `z ≥ z_tip`：`w = 1 − [(z−z_tip)² / ((z−z_tip)² + (d_d/ξ_max)²)]^1.5`；上侧 `z < z_tip`：`w = 1 − [(z_tip−z)² / ((z_tip−z)² + (d_s/ξ_max)²)]^1.5` | `proposed.boussinesq_weight` |
| 3 截断 | `z_tip − d_s ≤ z ≤ z_tip + d_d`（圆盘半径属另一层级：`a_eff = d_d/ξ_max = χD/2`、`a_s = d_s/ξ_max`；`ξ_max = 3.17`） | `proposed.kernel_extent` |
| 4 平均 | `q_c,avg = ∫ w·qc dz / ∫ w dz` | `proposed.qc_avg` |
| 5 折减 | `qp = α·q_c,avg`，`α = 0.70`（NEN 9997-1 打入桩） | `proposed.predict_qp` |

> **层级**：Prandtl 机构 → 一级尺度 `a_eff`（等效圆盘半径）→ `χ = a_eff(φ)/a_eff(30°)`
> → 派生距离 `d_d = ξ_max·a_eff`、`d_s = η·d_d`（窗口的两个端点）。
>
> 权重写成**分段形式**，不再引入中间量 `ξ` 与 `a`：分母是两侧距离除以 `ξ_max` 得到的圆盘
> 半径（`a_eff = d_d/ξ_max`、`a_s = d_s/ξ_max`）。注意 `d_d` 与 `a_eff` 恒差 `ξ_max = 3.17`
> 倍，不可互换——`d_d` 是"影响多深"，`a_eff` 是"等效圆盘多大半径"。

参数（4 个，全部有外部来源；实际可调仅 χ、η）：

| 参数 | 含义 | 取值 | 来源 |
|---|---|---|---|
| `χ` | 尺度因子 | 基线 1.0，区间 [0.85, 1.48]（φ 25–40°） | Prandtl 机构几何：χ = a_eff(φ)/a_eff(30°) = d_d^P(φ)/d_d^P(30°)（深度比≡半径比），a_eff(30°)=D/2、d_d^P(30°)=1.59D；φ=25/35/40° → 0.85/1.20/1.48 |
| `η` | 上/下侧（感知/发展）距离比 | **固定 1.0**（非拟合值） | 上侧为侧阻耦合（荷载传递），无解析解，故写作 `d_s = η·d_d`；取 1 由**线性保持性**确定：核为归一化加权平均，一阶矩 `μ₁ = 0.2603(1−η)D`，均匀线性剖面上 `δ = 0 ⟺ η = 1`（Randolph 2004 实证 δ = +0.04%、RMSE 1.50 kPa）；桩端尺度上该参数不可辨识，不按待标定处理。Hammer (2022) 的 d_s/d_d 为**锥尺度**量，只可借定性差异（数值口径见 `thin_layer_sensing_developing_distance.md` §3.2） |
| `ξ_max` | 距离 / 半径之比 | 固定 3.17 | 由锚定 a_eff(30°)=D/2 确定：ξ_max ≡ 2·d_d^P(30°)/D = d_d/a_eff，与 φ 无关 |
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
| 图 6 | `Fig_Zhang_phi_inversion.svg` | `04_标定与验证` | `5_parameter_analysis/validate_zhang_phi_eta.py` | Zhang (2020)：(a) 实测 qc + 反演 φ′（双 x 轴）(b) η=1 基线预测 vs 实测 |
| 图 7 | `Fig_Zhang_eta_sensitivity.svg` | `04_标定与验证` | `5_parameter_analysis/validate_zhang_phi_eta.py` | η 敏感性：(a) η=1 + η∈[0.5,2] 条带 (b) η=0.5/1/2 的 RMSE / R² 柱状 |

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
- **取值汇总**（单位：锥径 `d_c`；口径见 `thin_layer_sensing_developing_distance.md` §3.2）：

  | 土层 | `d_s`（感知，上侧） | `d_d`（发展，下侧） | 条件与来源 |
  |---|---|---|---|
  | **砂土** | **2–3** | **2–3**（近对称） | §5.4 围砂总结值 2–3 / 2。单次试验可偏离：Tehrani (2017) 密→松 `d_s = 5.1`、`d_d = 2.2–2.4`；松→密 `d_s = 2.8–3.0`、`d_d = 3.8–3.9`。5.1 为单个极端值，不作推荐 |
  | **黏土** | **≈1** | **2–6** | 软→硬 **≈2**；硬→软 **4–6**。⚠ 长值**只在贯入下卧软层时**出现，不是黏土固有属性。Wang (2019)；§6.1 推荐句「`d_s` 约 1 倍锥径、`d_d` 可达 6 倍」 |

- **要点（关键边界）**：该量是**锥尺度 d_c**、服务于**薄层识别**；砂近对称、黏下侧在特定层序下更长（见表）。
  数值口径统一见 `thin_layer_sensing_developing_distance.md` §3.2（唯一真相源），本处不另立数值。
  **不可直接移植到桩径 D 尺度的桩端核**：照搬 η = d_s/d_d 会给黏土 ≈1/6，而该值在 Randolph 2004
  均匀剖面上会系统性高估 5.4%（实测 η=1 处仅 +0.04%）→ 被数据排除。故 η 取 1，依据是线性保持性，
  不是 Hammer 的比例。

### 图 5 · 本文卷积核形状
- **功能**：(a) χ=0.85/1.00/1.48 的尺度效应；(b) η=0.5/1.0/2.0 的上下非对称。
- **读数**：χ=1、D=0.4 m 时 `a_eff = 0.200 m`、窗口 ±0.840 m（±2.10 D）、半高宽 0.652 D、等效半宽 0.940 D。
- **逻辑**：这张图是"核尺度由桩径而非锥径决定"的直接证据——旧核半高宽约 0.14 D，相差约 5 倍。

### 图 6 · Zhang (2020) φ′ 反演与基线预测
- **功能**：(a) 实测 `qc` 剖面 + 反演 φ′(z)（双 x 轴，Kulhawy–Mayne 1990，夹断 [25°,40°]，深度窗平滑 0.30 m）；(b) η=1、χ 由反演 φ′ 的预测曲线 vs 实测点。
- **基线（η=1、α=0.70，59 点）**：φ′ = 25.2–38.2°（γ′=17 kN/m³，均值 32.3°）→ χ = 0.86–1.37；RMSE = 1.014 MPa，bias = −0.200 MPa，R² = 0.368（1−SS_res/SS_tot）。
- **读数**：预测曲线逐深度独立加权平均、非拟合；η=1 的无参数基线即可跟随实测起伏。

### 图 7 · Zhang (2020) η 敏感性
- **功能**：(a) η=1 预测线 + η∈[0.5,2] 预测包络条带 + 实测点；(b) η = 0.5/1/2 三档的 RMSE（左轴）与判定系数（右轴）柱状。
- **指标**：η=0.5/1/2 → RMSE 1.071/1.014/0.926 MPa，R² 0.295/0.368/0.473。
- **读数**：RMSE 随 η 单调下降、无内部极小——本数据集为同一根桩连续贯入记录（非独立样本），**无法在场地内部标定 η**；η 标定须用离散桩端数据集（Amaliahaven 三桩）。

---

## 3. 图间逻辑关系

```
图1 土分类 ─┐
图2 α 传统 ─┼─> 图5 本文核（χ、η 的定义与量级）─> 图6–7 Zhang 验证（φ′ 反演 + η 敏感性）
图3 机制 ───┤
图4 锥尺度边界 ┘（说明为何不可直接搬用 d_s/d_d）
```

一句话：**图 1–4 立"为什么这样折减、尺度该多大"，图 5 给核，图 6–7 给误差与参数敏感性。**

---

## 4. 代码索引（代码 → 图）

| 脚本 | 产出 |
|---|---|
| `4_literature/unicone/unicone.py` | 图 1 |
| `4_literature/begemann/begemann.py` | 图 2 |
| `4_literature/uwa05/uwa05.py` | 图 3 |
| `4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py` | 图 4 |
| `1_method/plot_boussinesq_kernel.py` | 图 5 |
| `5_parameter_analysis/validate_zhang_phi_eta.py` | 图 6、图 7 + `Zhang_phi_eta_metrics.csv` |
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
  η∈[0.5,1.5] 为**敏感性示意带**（仅示偏离 η=1 的后果，不是标定区间））。
  数据表 → `0Data/generated/method_geometry/chi_phi_table.csv`。
- **工程应用：多数据集对比（2026-10-23 拆为四张独立图，`3_apply/`）**：
  - `Fig_TL2025_comparison.svg`（`TL2025_comparison.py`，2×2）：(a)(c) 65/100 mm
    六方法预测曲线对比；(b)(d) 1:1 对数分布。六方法正式口径：
    Koppejan α=0.70 / LCPC α=ICP-05（随桩径）/ de Boorder α=0.74 /
    De Beer 不乘 α / T&L2025 α=0.70 / 本文 χ=η=1 基线 α=0.70。
  - `Fig_Lehane_comparison.svg`（`Lehane_comparison.py`，1×2）：黏土场地，
    本文方法为砂土机构外推（适用边界检验）。
  - `Fig_Amaliahaven_comparison.svg`（`Amaliahaven_comparison.py`，1×2）：
    三桩 1:1 + 分组柱状；偏差 −1.8% / +6.8% / +3.6%。
  - `Fig_dataset_summary.svg`（`dataset_summary.py`，单幅）：全数据集
    （T&L 双桩径 + Lehane + Zhang + Amaliahaven）1:1 汇总，本文方法。
  指标 CSV → `0Data/generated/validation/`。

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
