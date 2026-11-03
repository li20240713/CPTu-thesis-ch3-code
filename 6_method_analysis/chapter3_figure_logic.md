# 第三章图件 · 编号 / 功能 / 逻辑关系 / 代码来源

> 2026-10-22 方法重构版。旧 λ 驱动核体系（含 ρ 敏感性、λ 敏感性/消融/标定、legacy 验证图）
> 已整体移出仓库，存档于 `.workbuddy/trash_20261022_legacy/`。本文档只登记**当前仓库真实存在**的图件。

路径一律相对仓库根 `Code/` 书写；公式唯一真相源为 `methods/prop_kernel.py`。

---

## 0. 本文方法（一句话 + 五步）

**一句话**：桩端阻力 = 桩端破坏区内 `qc` 按应力贡献加权平均后的代表值 × 折减系数。

```
实测 qc  --正向加权平均(桩径 D 尺度)-->  q_c,avg  --×α-->  qp
```

| 步骤 | 表达式 | 代码 |
|---|---|---|
| 1 影响尺度 | **一级量**（Prandtl 锚定）：`a_eff = χ·D/2`（下侧）、`a_s = η·a_eff`（上侧），其中 `a_eff(φ) = d_d^P(φ)/ξ_max`、`χ = a_eff(φ)/a_eff(30°)`，φ=30° 锚定 `a_eff = D/2`。**派生距离（字母对称）**：下侧发展距离 `d_d = ξ_max·a_eff = 1.585·χ·D`、上侧感知距离 `d_s = η·d_d` | `prop_prandtl.a_eff_from_phi` / `prop_kernel.a_effective` / `d_developing` / `d_sensing` |
| 2 权重（分段） | 下侧 `z ≥ z_tip`：`w = 1 − [(z−z_tip)² / ((z−z_tip)² + (d_d/ξ_max)²)]^1.5`；上侧 `z < z_tip`：`w = 1 − [(z_tip−z)² / ((z_tip−z)² + (d_s/ξ_max)²)]^1.5` | `prop_kernel.boussinesq_weight` |
| 3 截断 | `z_tip − d_s ≤ z ≤ z_tip + d_d`（圆盘半径属另一层级：`a_eff = d_d/ξ_max = χD/2`、`a_s = d_s/ξ_max`；`ξ_max = 3.17`） | `prop_kernel.kernel_extent` |
| 4 平均 | `q_c,avg = ∫ w·qc dz / ∫ w dz` | `prop_kernel.qc_avg` |
| 5 折减 | `qp = α·q_c,avg`，`α = 0.70`（NEN 9997-1 打入桩） | `prop_kernel.predict_qp` |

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

## 1. 图件编号总表（当前 6 张，另有图 5b `Fig_prop_chi_phi`）

| 图 | 文件 | 输出目录 | 代码 | 功能 |
|---|---|---|---|---|
| 图 1 | `Fig01_Unicone_classification.svg` | `01_文献分类/unicone` | `4_literature/unicone/unicone.py` | Unicone 法土分类图（Eslami & Fellenius 1997） |
| 图 2 | `Fig02_Begemann_fs-qc.svg` | `01_文献分类/begemann` | `4_literature/begemann/begemann.py` | Begemann (1969) fs–qc 图解法 + 折减系数 |
| 图 3 | `Fig03_UWA05_interface_friction.svg` | `01_文献分类/uwa05` | `4_literature/uwa05/uwa05.py` | UWA-05 砂土临界摩擦角 δf′–d50 关系 |
| 图 4 | `Fig04_Hammer_sensing_developing_distance.svg` | `01_文献分类/hammer_2022` | `4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py` | Hammer (2022) 感知/发展距离示意 |
| 图 5 | `Fig_prop_kernel_shape.svg` | `02_本文卷积核` | `1_method/prop_kernel_shape.py` | 本文核形状：(a) χ 尺度 (b) η 非对称 |
| 图 6 | `Fig_sand_zhang2020_cpt_pile_phi_inversion.svg` | `05_工程应用` | `3_apply/sand_zhang2020_cpt_pile.py` | Zhang (2020)：(a) 实测 qc + 反演 φ′（双 x 轴）(b) η=1 基线预测 vs 实测 |

> 原「图 7 · η 敏感性」已于 2026-11-02 删除（图与代码一并移除，见图 6 说明）。

不计入正式编号的中间底稿（`2Output/00_卷积方法/`）：
`1_Fig_BD2018_engineering_kernel.svg`、`2_Fig_BD2018_reproduction.svg`（`1_method/bd2018_kernel_shape.py`、`bd2018_fig5_reproduction.py`）、
`Comparison_Kernel.svg`（`1_method/tl2025_vs_bd2018_kernel.py`）。这些是 B&D2018 / T&L2025 对照核的调试曲线，属对照基准，不是本文方法。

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
- **η 不画敏感性图（2026-11-02 决定）**：η = 0.5/1/2 → RMSE 1.071/1.014/0.926 MPa、R² 0.295/0.368/0.473，
  **RMSE 随 η 单调下降、无内部极小**——本数据集是同一根桩的连续贯入记录（59 点，非独立样本），
  场地内部**无法标定 η**，画成"敏感性曲线"会被误读为存在最优 η。故原「图 7 · η 敏感性」删除，
  连续扫描（η 0.4–3.0，27 档）仍以数值形式留在 `0Data/generated/validation/Zhang_phi_eta_metrics.csv`；
  η 的标定须用离散桩端数据集（Amaliahaven 三桩）。

---

## 3. 图间逻辑关系

```
图1 土分类 ─┐
图2 α 传统 ─┼─> 图5 本文核（χ、η 的定义与量级）─> 图6 Zhang 验证（φ′ 反演 → χ(z)）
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
| `1_method/prop_kernel_shape.py` | 图 5 |
| `3_apply/sand_zhang2020_cpt_pile.py` | 图 6 + `Zhang_phi_eta_metrics.csv`（η 扫描数值，不画图） |
| `3_apply/other_tl2025_cpt_pile.py`、`clay_lehane1994_cpt_pile.py`、`sand_amaliahaven_cpt_pile.py`、`clay_kou2018_cpt_pile.py`、`sand_bittar2022_cpt_pile.py`、`clay_lehane2003_cpt_pile.py` | `05_工程应用/` 单场地对比（暂未编正式图号） |
| `1_method/bd2018_kernel_shape.py`、`tl2025_vs_bd2018_kernel.py`、`bd2018_fig5_reproduction.py` | `00_卷积方法/` 中间底稿 |

核心算法库（非单独成图）：`methods/prop_kernel.py`（本文核与预测）、`methods/utils.py`（`get_weights` 多方法分发）、
`methods/{bd2018,tl2025,begemann}.py`（对照滤波）、`methods/{koppejan,lcpc,de_border,de_beer}.py`（传统桩端平均技术）、
`methods/plot_style.py`（绘图格式）。

---

## 5. 待补图件（新框架尚未落地的部分）

| 待补项 | 需要的图 | 阻塞原因 |
|---|---|---|
| 六方法对比（koppejan / lcpc / de_beer / de_border / 本文 / T&L2025） | 分场地误差柱状图 + 1:1 散点 | 尚未落成正式脚本；各方法需配原文献 α，de_beer 不乘 α |
| η 标定 | η–NRMSE 曲线（分土类） | 需先定 α；η 与 α 强耦合 |

已落地（2026-10-22 补）：

- **χ(φ) 关系图** `Fig_prop_chi_phi.svg`（`1_method/prop_chi_phi.py`）：χ = d_d(φ)/d_d(30°)，
  几何单一真相源 `methods/prop_prandtl.py`。原硬编码四点表因重复计入楔形深 h 已废弃，
  **图中不再画其对照线**（2026-10-22 删）；变量字母一律斜体（mathtext，中文走 SimSun）。
  (b) 2026-10-23 改版：不再画横向延伸 L/D（核只沿深度加权，横向尺寸与 1D 卷积无关），
  改画**上/下作用范围**——纵轴为距桩端的距离（向下为正，0=桩端），
  下侧发展距离 d_d/D（= ξ_max·a_eff，理论）与上侧感知距离 η·d_d/D（η=1 基线，
  η∈[0.5,1.5] 为**敏感性示意带**（仅示偏离 η=1 的后果，不是标定区间））。
  数据表 → `0Data/generated/method_geometry/chi_phi_table.csv`。
- **工程应用：单场地对比（2026-10-23 拆为独立图，`3_apply/`）**：
  - `Fig_other_tl2025_cpt_pile.svg`（`other_tl2025_cpt_pile.py`，2×2）：(a)(c) 65/100 mm
    六方法预测曲线对比；(b)(d) 1:1 对数分布。六方法正式口径：
    Koppejan α=0.70 / LCPC α=ICP-05（随桩径）/ de Boorder α=0.74 /
    De Beer 不乘 α / T&L2025 α=0.70 / 本文 χ=η=1 基线 α=0.70。
  - `Fig_clay_lehane1994_cpt_pile.svg`（`clay_lehane1994_cpt_pile.py`，1×2）：黏土场地，
    本文方法为砂土机构外推（适用边界检验）。
  - `Fig_sand_amaliahaven_cpt_pile_profiles.svg` + `Fig_sand_amaliahaven_cpt_pile_error.svg`
    （`sand_amaliahaven_cpt_pile.py`）：前者 1×3 三桩六方法预测曲线 + 实测桩端值，
    后者三桩 1:1 散点 + RMSE 柱状内嵌；偏差 −1.8% / +6.8% / +3.6%。
  - `Fig_clay_kou2018_cpt_pile.svg`（`clay_kou2018_cpt_pile.py`，2026-11-02 新增）：Kou 2018
    黏土场地，同样属砂土机构外推的边界检验，暂未编正式图号。
  - `Fig_sand_bittar2022_cpt_pile.svg`（`sand_bittar2022_cpt_pile.py`，2026-11-02 新增）：
    Bittar 2022 UWA 风积砂 65 mm 模型桩，实测 qp 为连续记录（55 点，曲线对曲线配对），
    检验核尺度律在缩尺条件下是否成立（本文 −25.2%，LCPC −6.3% 最稳），暂未编正式图号。
  - `Fig_clay_lehane2003_cpt_pile.svg`（`clay_lehane2003_cpt_pile.py`，2026-11-02 新增）：
    Lehane 2003 Perth 冲积软土 0.35 m 方桩（D_eq = 0.395 m），实测 qp 连续记录 102 点，
    大深度（35 m）软土机构外推；本文 +49.9% 高估，Koppejan −2.5% / LCPC +1.9% 最稳，
    暂未编正式图号。
  - **全数据集 1:1 汇总图暂缺**：原 `Fig_dataset_summary.svg`（`dataset_summary.py`）只含
    T&L 双桩径 + Lehane + Zhang + Amaliahaven，缺 Bittar2022 / Lehane2003 / Kou2018，
    汇总口径不成立，已随脚本归档 `trash_20261102_redundant/`；
    2026-11-02 起三场地数据与脚本已迁入正式目录，场地齐备，汇总图可重做。
  指标 CSV → `0Data/generated/validation/`。

---

## 6. 存档实验（未成图，结论入正文用）

有两组实验做过、算出了结果，但**决定不入图**（脚本、图、指标 CSV 原样保留在 `.workbuddy/trash_*/`，
可随时恢复重跑）。此处只存**可直接写进正文的文字结论**与**不入图的理由**，避免日后重复劳动。

### 6.1 薄层注入半合成实验（`trash_20261026_thinlayer/`）

**目的**：Randolph (2004) 是均匀 NC 剖面，核效应仅约 1%（任何对称核作用在近线性剖面上近似恒等），
要让不同核显出差别，须人为注入薄层。

**做法**：以实测剖面二次拟合为母本，在 8 m 处注入 H/D = 0.25–4 的锐界面矩形层（×2 硬 / ×0.5 软，
加性常幅值），比较层响应幅值保留率 R = max|层响应| / |Δq|。三个核：本文 Boussinesq、CEM 高斯型、B&D2018。

**结果（硬层 R）**：

| H/D | 0.25 | 0.5 | 1.0 | 2.0 | 4.0 | 等价宽度 | H\*₉₀ |
|---|---|---|---|---|---|---|---|
| 本文核 | 0.168 | 0.322 | 0.573 | 0.855 | 1.000 | 1.545 D | **2.48 D** |
| CEM 核 | 0.073 | 0.142 | 0.278 | 0.520 | 0.840 | 3.565 B | > 4 D |
| B&D2018 | 0.096 | 0.122 | 0.174 | 0.276 | 0.482 | 7.603 d_c | > 4 D |

**⚠ 为什么不入图（尺度口径陷阱，写作不可忽略）**：三个核被统一施加在**同一个 1.0 m 原型锥**
（Randolph 的 10 mm 模型锥 × 100 g）上，于是 B&D 的 7.603 d_c 变成了 **7.6 m**。但 B&D 的核是为
**3.57 cm 实尺锥**设计的，那时其等价宽度仅 **0.27 m**；而本文桩端核（D = 0.356 m）为 **0.55 m**——
**现实中 B&D 核比本文核窄近一倍**。图中的"本文核最紧凑"纯粹是把 d_c 放大成 1.0 m 的产物，
若入图会与第三章"本文核用于取代表值、不用于薄层识别"的定位自相矛盾（读者会问：核又宽又钝，
何来分辨力强）。此外 (b) 的 R 值只是核几何的自证，无独立实测支撑，**不得作为验证证据**。

**可留用的文字结论（两条）**：

1. 本文核的窗口总跨度为 `d_s + d_d = 1.585(1+η)D`，η = 1 时 **3.17 D**；且 ξ_max 处**硬截断**，
   权重由 `w(ξ_max) = 0.133` 直接跳为 0——在 `Fig_prop_kernel_shape` 上可直接看到这个台阶。
   这是核的已知物理缺陷（真实影响区应缓变衰退），论文"局限性"节应主动声明。
2. 线性核（本文）的硬层与软层 R 严格相等（CSV 自洽校验通过）；B&D2018 因 ρ 的非线性，
   软层响应反而更强（H/D = 1 时 0.337 vs 0.174）——说明**非线性核不满足叠加性**，
   这一条可作为"为何本文取线性弹性权重"的旁证。

### 6.2 离心机 φ′→χ 反演链检验（`trash_20261026_phi_chi/`）

**目的**：回答"χ 凭什么夹在 [0.85, 1.48]（φ′ 25–40°）"。

**做法**：qc + σ′ᵥ → Kulhawy–Mayne 反演 φ′ → χ(φ′)，两组离心机数据（Lee 1990 四档加速度、
Kim 2016 三组），统计 φ′ 越界比例。

**结果**：

| 数据 | N_g | φ′ 均值 | 超 40° 比例 | χ 范围 |
|---|---|---|---|---|
| Lee T1 | 10 | 44.8° | **100%** | 1.48（撞上限） |
| Lee T2 | 20 | 42.4° | **100%** | 1.48（撞上限） |
| Lee T3 | 40 | 39.6° | 43.2% | 1.37–1.48 |
| Lee T4 | 80 | 36.4° | 0% | 1.21–1.37 |
| Kim S1 | 30 | 32.1° | 0% | 0.85–1.20（**95.9% 在域内**） |
| Kim S2 | 30 | 32.8° | 0% | 0.85–1.23（96.9%） |
| Kim S3 | 30 | 33.2° | 0% | 0.86–1.25（99.0%） |

**文字结论（可直接引用）**：**低 g 级（低应力、高 qc）下 Kulhawy–Mayne 外推偏高，φ′ 达 42–45°、
100% 越过 40° 上限、χ 被迫夹断；30 g 的 Kim 数据有 96–99% 落回域内。** 故 χ 的夹断不是随手设的，
而是**低应力高 qc 域的必要保护**——论文须显式声明该适用域，否则审稿人必问"凭什么夹断"。

**⚠ 为什么不入图**：

1. Lee 的 Ng 与 T1–T4 的对应是脚本**假定**的（原文献未逐档给出）。结论本身稳健——
   σ′ᵥ 每翻倍 φ′ 仅降 1.66°，要让 T1 的 44.8° 落回域内需 Ng 差 8 倍，不可能；
   但**具体数值不可作定量证据**。
2. Kim 那两格与现有 `Fig_sand_kim2016_cpt.svg` 的 (b) 子图重复（同一套 φ′→χ 链、同样三个
   Kim 序列），唯一独有内容只有 Lee 的两格——不值得为两格单独出一张图。

> 关联：`6_method_analysis/thin_layer_sensing_developing_distance.md` §3.2（Hammer 距离唯一真相源）；
> `Fig_prop_chi_phi.svg`（χ(φ) 与上下作用范围）、`Fig_sand_kim2016_cpt.svg`（Kim 的 χ(z)）。

---

## 7. 变更记录

- **2026-11-03（`Fig_sand_bittar2022_cpt_pile` 版式同步）**：按 Lehane2003 定稿版式改造——
  (a) 只画实测 qc（浅蓝 `#5B9BD5` 实线 lw=1，0–8 MPa 步长 2）+ 上轴反演 φ′（青绿
  `#168C83` 虚线，30–42° 步长 3，数据 34.6–40.0°），图例两项；删去原「实测 qp 深度
  区间参考线」；(b) 六方法换深海军蓝系配色线型（同 Lehane2003 表），试验数据改
  空心圆无连线，0–8 MPa 步长 2，图例单框 7 项右上角。布局同款（top=0.915 /
  bottom=0.110）。指标与方法口径不变（重跑逐项一致）：本文 −25.2%，LCPC −6.3% 最稳。

- **2026-11-03（`Fig_clay_lehane2003_cpt_pile` 版式重做）**：当天先试 12×10 / 2×2 四图
  （(a) qc+qp 双 x 轴、(b) 六方法、(c) 相对误差剖面、(d) 方法×深度误差热力图），
  经用户审定后**改回 1×2 双子图**（12×6 in；面板布局在参考位置 top=0.89 / bottom=0.085
  基础上**整体上移约 0.025**，即 top=0.915 / bottom=0.110，上下留白 0.023 / 0.012 in）
  并删去 (c)(d)。最终版式：
  (a) **双 x 轴**——下轴实测 qc（浅蓝 `#5B9BD5` 实线 lw=1，0–15 MPa 步长 3）+
  上轴反演 φ′（青绿 `#168C83` 虚线 lw=1.3，25–42° 刻度 5，曲线来自
  `chi_interpolator` 的 φ 剖面、经 0.30 m 深度窗平滑），图例两项「实测 qc / 反演 φ′」；
  (b) 六方法配色线型换为用户指定的深海军蓝系（De Beer 长虚线、T&L2025 短点划线用
  自定义 dash），试验数据空心圆无连线，0–10 MPa 步长 2，图例 (b) 内单框 7 项
  （黑框 1.5，右上角）。⚠ 双 x 轴必须用 `twiny()`（共享深度轴）：`twinx()` 共享 x，
  会把下轴 qc 的 0–15 压成上轴范围、qc 曲线整个跑出视野——上一版 2×2 的 qp 上轴
  即有此隐性 bug。指标与方法口径不变（重跑逐项一致）：本文 +49.9%，
  Koppejan −2.5% / LCPC +1.9% 最稳。

- **2026-11-03（`1_method/` 脚本与图件统一改名）**：确立本目录命名规则
  `<方法归属>_<主题>.py`，去掉无信息量的 `plot_` / `reproduce_` 动词前缀；
  正式编号图件名同步为 `Fig_` + 脚本名。改名清单：`plot_boussinesq_kernel.py` →
  `prop_kernel_shape.py`（图 5，图件 `Fig_Boussinesq_kernel` → `Fig_prop_kernel_shape`）、
  `plot_chi_phi.py` → `prop_chi_phi.py`（图 5b，图件 `Fig_chi_phi` → `Fig_prop_chi_phi`）、
  `plot_bd2018_kernel.py` → `bd2018_kernel_shape.py`、`plot_tl2025_kernel.py` →
  `tl2025_vs_bd2018_kernel.py`、`reproduce_bd2018.py` → `bd2018_fig5_reproduction.py`
  （后三者输出 `00_卷积方法/` 底稿，图件名不变）。**图号 5 / 5b 不变**，
  五个脚本重跑后图件内容与改名前逐项一致（SVG 仅 `<dc:date>` 渲染时间戳不同）；
  `prop_kernel_shape.py` 的输出路径顺手由硬编码改为 `paths.output()`。
  至此全库三层命名闭环：`methods/` 看方法归属（`prop_`）、`3_apply/` 与
  `5_parameter_analysis/` 看场地数据（土性_来源）、`1_method/` 看方法归属 + 主题。
- **2026-11-02（迁移 Bittar2022 / Lehane2003）**：按 Kou2018 同一逻辑迁入正式目录——
  数据 `0Data/Bittar2022/Bittar2022_Fig3.mat`、`0Data/Lehane2003/Lehane2003_Fig.mat`
  （各配 README，来源为 `0Data/otherdata/2026_CEM_CPT_Pile/` 他人 JGGE 投稿配套材料）；
  脚本 `3_apply/sand_bittar2022_cpt_pile.py`（UWA 风积砂 65 mm 模型桩，缩尺尺度律检验）、
  `3_apply/clay_lehane2003_cpt_pile.py`（Perth 冲积软土 0.35 m 方桩 D_eq=0.395 m，
  大深度软土机构外推）；图 `2Output/05_工程应用/` 同名 SVG，指标 CSV 入
  `0Data/generated/validation/`。两者实测 qp 均为**连续贯入记录**（55/102 点），
  与 Kou 的离散桩端点不同，预测-实测按曲线逐点配对。至此 §5 所述
  "全数据集汇总图缺三场地"的问题已补齐，汇总图可重做。暂未编正式图号。
- **2026-11-02（删除 η 敏感性图）**：原「图 7 · `Fig_sand_zhang2020_cpt_pile_eta_sensitivity.svg`」
  连同绘图代码一并删除。理由：η 在 Zhang 数据集不可辨识（RMSE 随 η 单调下降，
  0.5/1/2 → 1.071/1.014/0.926 MPa），画敏感性图容易被读成"存在最优 η"；
  连续扫描数值仍由 `3_apply/sand_zhang2020_cpt_pile.py` 写入
  `0Data/generated/validation/Zhang_phi_eta_metrics.csv`（不画图）。图件归档
  `.workbuddy/trash_20261102_zhang_eta/`（未删除）。当前正式图件由 7 张降为 **6 张**（另有图 5b）。
- **2026-11-02（本文方案三件套加 `prop_` 前缀）**：`methods/` 中构成本文方案的三模块统一改名，
  使其在目录里成组可辨、且不与文献方法（bd2018 / tl2025 / begemann）混淆：
  `prandtl.py` → `prop_prandtl.py`（Prandtl 机构几何 → `χ(φ)`、`a_eff`、`d_d^P`）、
  `proposed.py` → `prop_kernel.py`（Boussinesq 加权核 + `qc_avg`/`scan_qp` 预测引擎）、
  `phi_cpt.py` → `prop_phi_cpt.py`（`q_c → φ′` 反演、`χ(z)`）。
  三者构成链 `q_c → φ′ → χ/几何 → 核 → q_p`。**旧名不保留转发壳**，全库 import 与文档引用
  一次性改齐；方法键字符串 `"proposed"`、函数 `proposed_kernel`、符号别名
  `chi_from_phi_prandtl` 均未改动（它们指方法/函数本身，不是模块名）。
- **2026-11-02（归档重复脚本）**：`3_apply/` 移出 `dataset_summary.py`（数据集不全）、
  `predict_qp.py`（被 `other_tl2025_cpt_pile.py` 覆盖）、`plot_qp_profile.py`
  （被 `sand_amaliahaven_cpt_pile.py` 覆盖）至 `.workbuddy/trash_20261102_redundant/`。
- **2026-11-02（目录分工）**：`3_apply/` 与 `5_parameter_analysis/` 按**是否做桩端 qp 预测**
  重新分工：三个**锥尺度、无桩端数据**的验证脚本从 `3_apply/` 移入 `5_parameter_analysis/`
  （文件名不变：`clay_randolph2004_cpt.py`、`clay_randolph2004_cpt_linearity.py`、
  `sand_kim2016_cpt.py`，图件仍留 `04_标定与验证/`）；Zhang (2020) 砂土场地脚本
  `validate_zhang_phi_eta.py` → `3_apply/sand_zhang2020_cpt_pile.py`，其两张图随脚本
  移入 `05_工程应用/` 并改名为 `Fig_sand_zhang2020_cpt_pile_phi_inversion.svg`、
  `Fig_sand_zhang2020_cpt_pile_eta_sensitivity.svg`（**图号 6/7 不变**；其中图 7 已于同日删除，见本记录首条）。
- **2026-11-02（命名统一）**：`3_apply/` 下**单场地**脚本统一为 `<土性>_<来源>_cpt[_pile]`
  规则，图件名与脚本同名（加 `Fig_` 前缀，库内惯例）。改名对照：
  `TL2025_comparison.py`→`other_tl2025_cpt_pile.py`（土性无记录，归"其他"）、
  `Lehane_comparison.py`→`clay_lehane1994_cpt_pile.py`、
  `Amaliahaven_comparison.py`→`sand_amaliahaven_cpt_pile.py`、
  `Centrifuge_CPT_validation.py`→`sand_kim2016_cpt.py`、
  `Randolph2004_validation.py`→`clay_randolph2004_cpt.py`、
  `Randolph2004_linearity.py`→`clay_randolph2004_cpt_linearity.py`；
  新增 `clay_kou2018_cpt_pile.py`（Kou 2018 黏土场地）。**无桩端的纯锥数据集省略 `_pile` 段**；
  跨场地/主程序三个（`dataset_summary.py`、`predict_qp.py`、`plot_qp_profile.py`）**沿用原名**
  （三者已于 2026-11-02 晚全部归档，见下条）。
  本轮只改名不重算，图内容未变。
- **2026-11-02（清理重复/不合用脚本）**：`3_apply/` 移出三个脚本至
  `.workbuddy/trash_20261102_redundant/`（未删除，可随时取回）——
  ① `dataset_summary.py`（全数据集 1:1 汇总，**数据集不全**：缺 Bittar2022 / Lehane2003 /
  Kou2018，汇总结论不成立）；② `predict_qp.py`（T&L2025 双桩径四核版 Fig15，已被同场地
  `other_tl2025_cpt_pile.py` 的六方法 2×2 完整覆盖）；③ `plot_qp_profile.py`
  （Amaliahaven P02/P09/P10 逐桩剖面 Fig19–21，已被同场地 `sand_amaliahaven_cpt_pile.py`
  的三桩曲线 + 1:1 + 柱状覆盖，且图件早已不在 `2Output/`）。
  连带产物 `Fig_dataset_summary.svg`、`Fig15_65mm_100mm_prediction.svg`、
  `Dataset_summary_metrics.csv` 一并归档。**全数据集汇总图列为待补**（见 §5 工程应用）。
- **2026-11-02**：新增第 6 节"存档实验"——薄层注入（`trash_20261026_thinlayer/`）与离心机 φ′→χ
  （`trash_20261026_phi_chi/`）两组实验**不入图**，仅存文字结论与不入图理由；
  `methods/cem2024.py` 随薄层脚本一并归档（`trash_20261026_cem2024/`）。
- **2026-10-22**：方法重构为 Boussinesq 弹性加权（桩径 D 尺度）。移除旧 λ 驱动核及其全部图件：
  `Fig05_Proposed_kernel_comparison`、`Fig07/Fig08/Fig10`（ρ 与超参敏感性）、
  `Fig09a/b/c`（λ 效应、深度敏感带、消融）、`Fig11~Fig14`（legacy 验证与 λ 标定）、
  `Fig15~Fig21`（旧口径工程应用）。对应脚本 11 个一并移出，存档 `.workbuddy/trash_20261022_legacy/`。
- **2026-10-22（晚）**：① 脚本生成的数据文件统一迁入 `0Data/generated/<主题>/`
  （method_geometry / validation / application，经 `paths.generated()`，与来源数据分开）；
  ② `Fig_chi_phi.svg`（今 `Fig_prop_chi_phi`）版式修订：变量字母改斜体、删除旧四点表对照线、
  图例/公式避让面板标号 (a)(b)。
