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
| 1 影响尺度 | `a_eff = χ·D/2`（下侧）；`a_s = κ·a_eff`（上侧） | `proposed.a_effective` |
| 2 权重 | `w(ξ) = 1 − [ξ²/(1+ξ²)]^1.5`，`ξ = \|z−z_tip\|/a` | `proposed.boussinesq_weight` |
| 3 截断 | `\|z−z_tip\| ≤ ξ_max·a`，`ξ_max = 4.2` | `proposed.kernel_extent` |
| 4 平均 | `q_c,avg = ∫ w·qc dz / ∫ w dz` | `proposed.qc_avg` |
| 5 折减 | `qp = α·q_c,avg`，`α = 0.70`（NEN 9997-1 打入桩） | `proposed.predict_qp` |

参数（4 个，全部有外部来源；实际可调仅 χ、κ）：

| 参数 | 含义 | 取值 | 来源 |
|---|---|---|---|
| `χ` | 破坏区尺度因子 | 基线 1.0，区间 [0.87, 1.40] | Prandtl 滑移线：χ=1 ↔ φ=30°；φ=25/35/40° → 0.87/1.17/1.40 |
| `κ` | 上/下侧尺度比 | 基线 1.0，待标定 | 上侧为侧阻耦合（荷载传递），无解析解；Hammer (2022) 的 d_s/d_d 为**锥尺度**量，只可借定性差异 |
| `ξ_max` | 截断位置 | 固定 4.2 | Prandtl 机构 φ=30°；钝感（ξ=4 处 w 仅 8.7%） |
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
| 图 5 | `Fig_Boussinesq_kernel.svg` | `02_本文卷积核` | `1_method/plot_boussinesq_kernel.py` | 本文核形状：(a) χ 尺度 (b) κ 非对称 |
| 图 6 | `Fig_Boussinesq_Zhang_validation.svg` | `04_标定与验证` | `5_parameter_analysis/boussinesq_validation.py` | Zhang (2020) 基线验证 + χ/κ 扫描 |

不计入正式编号的中间底稿（`2Output/00_卷积方法/`）：
`1_Fig_BD2018_engineering_kernel.svg`、`2_Fig_BD2018_reproduction.svg`（`1_method/plot_bd2018_kernel.py`、`reproduce_bd2018.py`）、
`Comparison_Kernel.svg`（`1_method/plot_tl2025_kernel.py`）。这些是 B&D2018 / T&L2025 对照核的调试曲线，属对照基准，不是本文方法。

---

## 2. 逐图说明

### 图 1 · Unicone 土分类图
- **功能**：按 `qc`、`fs`、`u2` 与 `Rf` 划分土类，为"哪一层该用哪套参数"提供分类依据。
- **要点**：本文的 χ、κ 按土类取值的分类基础来自此处。

### 图 2 · Begemann fs–qc 图解法
- **功能**：`fs–qc` 图上按桩型（打入/钻孔）取折减系数，是"用 qc 换算承载力的经验传统"中最直接的一支。
- **要点**：说明折减系数 α 的历史来源；本文 α=0.70 取自 NEN 9997-1，同属这一传统。

### 图 3 · UWA-05 界面摩擦角
- **功能**：砂土桩-土界面摩擦角随 `d50` 与相对密实度变化。
- **要点**：为"桩端与锥尖破坏机制不同、需折减"提供机制侧证据。

### 图 4 · Hammer (2022) 感知/发展距离
- **功能**：锥尖在薄层中的 sensing（上）/developing（下）过渡距离示意。
- **要点（关键边界）**：该量是**锥尺度 d_c**、服务于**薄层识别**；砂近对称（2–3 d_c），黏上侧约 1 d_c、下侧 4–6 d_c。
  **不可直接移植到桩径 D 尺度的桩端核**，本文只借用"砂近对称、黏下侧更长"的定性机制，κ 数值须在桩尺度自行标定。

### 图 5 · 本文卷积核形状
- **功能**：(a) χ=0.87/1.00/1.40 的尺度效应；(b) κ=0.5/1.0/2.0 的上下非对称。
- **读数**：χ=1、D=0.4 m 时 `a_eff = 0.200 m`、窗口 ±0.840 m（±2.10 D）、半高宽 0.652 D、等效半宽 0.940 D。
- **逻辑**：这张图是"核尺度由桩径而非锥径决定"的直接证据——旧核半高宽约 0.14 D，相差约 5 倍。

### 图 6 · Zhang (2020) 基线验证
- **功能**：(a) `qc` 剖面 + 本文 `qp(z)` 扫描 + 实测点；(b) χ 扫描；(c) κ 扫描。
- **基线（χ=κ=1、α=0.70，59 点）**：RMSE = 1.01 MPa，bias = −0.17 MPa，R² = 0.397。
- **读数**：χ 从 0.87 到 1.40，RMSE 仅 1.02→0.99（不敏感）；κ 扫描最优撞上界 3.0（在补偿 α），故 κ 必须在 α 确定后标定。

---

## 3. 图间逻辑关系

```
图1 土分类 ─┐
图2 α 传统 ─┼─> 图5 本文核（χ、κ 的定义与量级）─> 图6 基线验证（χ/κ 敏感性）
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
| Amaliahaven 场地验证（P02/P09/P10） | `qc` 剖面 + `α·qm` + 实测 `qp` | 旧图按未乘 α 的 `qm` 画，量纲错位；需按 `qp = α·q_c,avg` 重做 |
| 六方法对比（koppejan / lcpc / de_beer / de_border / 本文 / T&L2025） | 分场地误差柱状图 + 1:1 散点 | 尚未落成正式脚本；各方法需配原文献 α，de_beer 不乘 α |
| κ 标定 | κ–NRMSE 曲线（分土类） | 需先定 α；κ 与 α 强耦合 |
| T&L2025 双桩径演示 | 65/100 mm 双桩径 `qp` 对比 | 数据无来源记录，暂不作论文依据 |

---

## 6. 变更记录

- **2026-10-22**：方法重构为 Boussinesq 弹性加权（桩径 D 尺度）。移除旧 λ 驱动核及其全部图件：
  `Fig05_Proposed_kernel_comparison`、`Fig07/Fig08/Fig10`（ρ 与超参敏感性）、
  `Fig09a/b/c`（λ 效应、深度敏感带、消融）、`Fig11~Fig14`（legacy 验证与 λ 标定）、
  `Fig15~Fig21`（旧口径工程应用）。对应脚本 11 个一并移出，存档 `.workbuddy/trash_20261022_legacy/`。
