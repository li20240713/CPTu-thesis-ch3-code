# 第三章图件 · 编号 / 功能 / 逻辑关系 / 代码来源

> **路径约定**：本文档位于 `6_method_analysis/`，文中出现的 `methods/…`、`2Output/…`、`3_apply/…` 等路径均相对仓库根 `Code/` 书写。
>
> 本文档对第三章全部输出图进行**重新连续编号**，逐图说明功能、图间逻辑关系、**对应公式**与代码出处，作为论文图表排版的索引。
> 说明：本文档给出的"图 1～图 15"为**逻辑图序**（消除原 Fig06 / Fig09 跳号），磁盘文件名暂未改动；如需同步重命名文件并回改脚本 `save` 路径，请另行确认。

---

## 本文卷积方案详细说明（Proposed Convolution Scheme）

本节给出全文核心——本文方法（Proposed）卷积核的完整定义与公式链，后续图 5～15 均以此为基础。公式唯一真相源为 `methods/proposed.py`，脚本内不重复定义。

### 1. 基本思想：$q_c$ 卷积得到 $q_p$

利用 CPT/CPTu 锥尖阻力 $q_c$ 曲线，通过**滑动卷积核 $w$** 得到桩端阻力 $q_p$，替代传统"取桩端上下某深度范围 $q_c$ 均值作代表值"的经验做法：

$$
q_p(z_{\text{tip}})
= \frac{\displaystyle\int q_c(z)\, w(z-z_{\text{tip}})\,\mathrm{d}z}
       {\displaystyle\int w(z-z_{\text{tip}})\,\mathrm{d}z}
$$

其中 $z_{\text{tip}}$ 为桩尖（锥尖）当前深度，$w$ 为归一化卷积核（加权平均形式，与积分步长 $\Delta z$ 无关）。

### 2. 归一化深度与比强度

- **归一化深度**：$z' = (z - z_{\text{tip}})/d_c$，特征长度 $d_c = 0.0357\ \text{m}$（即 1 个锥径，与 Hammer 2022 的 $d_s/d_d$ 量级一致）。
- **比强度**（逐点）：$\rho = q_c / q_{c,\text{tip}}$，即窗口内每点锥尖阻力与当前桩尖锥尖阻力之比，是驱动核形状、影响范围与非对称性的核心量。

### 3. 本文卷积核：$w = k_1 \cdot k_2$

本文核由**几何核 $k_1$** 与**强度修正项 $k_2$** 相乘构成，逐深度点计算：

$$
w(z') = k_1(z')\cdot k_2(\rho)
$$

其内部七步公式链如下：

**① 非对称系数 $\lambda$**

$$
\lambda = A\tanh\big[B(\rho-1)\big]
$$

- 满足 $\lambda(1)=0$（均匀土 $\rho=1$ 时核对称）与 $|\lambda|\le A$（天然有界，无需限幅，几何核恒正无 NaN）。
- 物理含义：$\lambda>0$ 表示界面下方（发展侧）影响范围大于上方（感知侧），即"非对称"。

**② 特征长度 $z_{50}$**（影响区尺度控制）

$$
z_{50} = 2.0 + \frac{7.5\,\rho}{\sqrt{35 + (\rho-4)^2}}
$$

**③ 基础半宽 $d_0$**

$$
d_0 = \frac{z_{50} + 5}{3.5}
$$

**④ 上下非对称半窗 $d_s$（感知）/$d_d$（发展）**

$$
d_s = d_0\,(1 - b\lambda), \qquad d_d = d_0\,(1 + b\lambda)
$$

- 命名对齐 Hammer (2022)：$d_s$（sensing，桩尖以上 $z'<0$）、$d_d$（developing，桩尖以下 $z'\ge0$）。
- $\lambda=0$ 时 $d_s=d_d=d_0$（对称）；$b$ 为半窗幅度系数，$b=0.5$ 使 $A=1.3$ 时最大 $b\lambda\approx0.65<1$，半窗恒正。

**⑤ 几何核 $k_1$**

$$
k_1 = \left[\frac{1}{(|\zeta|/d)^3 + 1}\right]^{2.5},
\qquad d = \begin{cases} d_s, & z'<0 \\ d_d, & z'\ge0 \end{cases}
$$

其中 $\zeta=z'$，$d$ 按分支取上方 $d_s$ / 下方 $d_d$，从而在界面两侧产生非对称衰减。

**⑥ 强度修正项 $k_2$**

$$
k_2 = \begin{cases}
\dfrac{2}{1+\rho^2}, & \rho \ge 1 \quad(\text{强层})\\[6pt]
1 + 2\,|\ln\rho|, & \rho < 1 \quad(\text{弱层})
\end{cases}
$$

**⑦ 组合与归一化**：$w = k_1 \cdot k_2$，归一化分三种模式——
- `tip`（锥尖=1，$w/w_{\text{tip}}$）：用于核形状对比图；
- `integral`（$\sum w = 1$）：用于卷积预测；
- `none`（原始 $k_1 k_2$）：调用处自行归一化。

### 4. 超参数取值汇总

| 参数 | 符号 | 取值 | 含义 |
|:---|:---:|:---:|:---|
| 幅度 | $A$ (LAM_A) | 1.3 | 非对称系数 $\lambda$ 的幅度上界 $|\lambda|\le A$ |
| 陡度 | $B$ (LAM_B) | 1.0 | $\lambda=A\tanh[B(\rho-1)]$ 在 $\rho=1$ 附近的过渡陡度 |
| 半窗系数 | $b$ (ASYM_B) | 0.5 | 上下非对称半窗幅度 $d_s=d_0(1-b\lambda)$、$d_d=d_0(1+b\lambda)$ |
| 特征长度 | $d_c$ (DC_STANDARD) | 0.0357 m | 归一化深度尺度（= 1 锥径） |
| 比强度裁剪 | $\rho$ | $[0.05, 20]$ | 数值稳定性裁剪区间 |

### 5. 与三种经典核的关系（对照基准）

| 方法 | 核形式 | 关键特征 |
|:---|:---|:---|
| Begemann (1969) | 硬边界截断盒 | $z'\in[-8,\ 3.5]$ 内 $w=1$，非此即零 |
| B&D2018 | $w = C_1 \cdot w_2$ | $C_1$ 分段、$z_{50,\text{dyn}}$ 随 $\rho$ 动态，连续衰减 |
| T&L2025 | $w = w_1 \cdot w_2$ | $z_{50}=4e^{\rho/2}-2.5\rho^4$，连续衰减 |
| **本文方法** | $w = k_1 \cdot k_2$ | 非对称半窗 $d_s\ne d_d$，由 $\lambda(\rho)$ 驱动 |

---

## 0. 总览：五阶段叙事链

研究主线：**利用 CPT/CPTu 锥尖阻力 $q_c$ 曲线，通过卷积核得到桩端阻力 $q_p$ 曲线**，替代传统"取桩端上下某深度范围 $q_c$ 均值作代表值"的经验做法。

```
研究问题：qc 卷积 → qp
   │
   ├─ ① 文献分类（图 1～4）      老方案局限 + 卷积物理基础（Hammer 感知/发展距离）
   │        ↓
   ├─ ② 本文卷积核（图 5）       提出非对称卷积核 w = k1·k2，与三种经典核同框对比
   │        ↓
   ├─ ③ 参数敏感性（图 6～8）     ρ / A / B 对核形状、影响范围、非对称性的响应
   │        ↓
   ├─ ④ 标定与验证（图 9～12）    λ 标定对照 Hammer 物理区间 + Lehane/Zhang 实测验证
   │        ↓
   └─ ⑤ 工程应用（图 13～15）     真实桩径预测 + 分层土界面案例 + 黏土案例
```

---

## 1. 重新编号对照总表

| 新编号 | 原文件名 | 所在目录 | 代码文件 | 一句话功能 |
|:---:|:---|:---|:---|:---|
| 图 1 | Fig01_Unicone_classification.svg | 01_文献分类 | 4_literature/unicone/unicone.py | Unicone 法土分类图（Eslami & Fellenius 1997） |
| 图 2 | Fig02_Begemann_fs-qc.svg | 01_文献分类 | 4_literature/begemann/begemann.py | Begemann (1969) fs–qc 图解法 + 折减系数图 |
| 图 3 | Fig03_UWA05_interface_friction.svg | 01_文献分类 | 4_literature/uwa05/uwa05.py | UWA-05 砂土桩-土临界摩擦角 δf′ 与 d50 关系 |
| 图 4 | Fig04_Hammer_sensing_developing_distance.svg | 01_文献分类 | 4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py | Hammer (2022) 感知距离 ds / 发展距离 dd 示意图 |
| 图 5 | Fig05_Proposed_kernel_comparison.svg | 02_本文卷积核 | 1_method/proposed_kernel_comparison.py | 本文方法 vs Begemann/B&D2018/T&L2025 核形状对比 |
| 图 6 | Fig07_rho_kernel.svg | 03_参数敏感性 | 5_parameter_analysis/rho_sensitivity.py | 比强度 ρ 对核形状的影响 |
| 图 7 | Fig08_rho_Z50.svg | 03_参数敏感性 | 5_parameter_analysis/rho_sensitivity.py | ρ 对感知/发展距离 ds/dd 的影响 |
| 图 8 | Fig10_hyperparams_lambda_rho.svg | 03_参数敏感性 | 5_parameter_analysis/hyperparams_sensitivity.py | 超参数 A/B 对非对称系数 λ(ρ) 的敏感性 |
| 图 9 | Fig11_Lehane_validation.svg | 04_标定与验证 | 5_parameter_analysis/validate_lehane.py | Lehane (1994) 黏土场地 qc→qp 定量验证 |
| 图 10 | Fig12_lambda_calibration_ratio.svg | 04_标定与验证 | 5_parameter_analysis/lambda_calibration.py | λ 标定：非对称比 dd/ds 对照 Hammer 区间 |
| 图 11 | Fig13_lambda_calibration_distance.svg | 04_标定与验证 | 5_parameter_analysis/lambda_calibration.py | λ 标定：绝对 ds/dd 对照 Hammer 端元 |
| 图 12 | Fig14_Zhang_validation.svg | 04_标定与验证 | 5_parameter_analysis/validate_zhang.py | Zhang (2020) 变 ρ 桩端阻力验证 |
| 图 13 | Fig15_65mm_100mm_prediction.svg | 05_工程应用 | 3_apply/predict_qp.py | 65 mm / 100 mm 桩径桩端阻力 qp 预测对比 |
| 图 14 | Fig16_17_case_comparison.svg | 05_工程应用 | 3_apply/case_layered_soil.py | 分层土界面案例对比（T&L2025 / B&D2018） |
| 图 15 | Fig18_Case1_qp_convolution.svg | 05_工程应用 | 3_apply/case_lehane.py | Lehane 黏土案例 qp 卷积（qt/u2、su、qc→qp） |

> 原编号跳号说明：原序列中 **Fig06**（未启用）与 **Fig09**（原 ρ–k2 图，已删除）为空洞，故本文档连续重排为 1～15。

---

## 2. 分阶段详述（功能 · 逻辑 · 代码 · 公式）

### 阶段① 文献分类（图 1～4）

**逻辑作用**：交代研究背景——传统"经验/均值法"的局限，以及卷积方法的物理来源，为提出本文卷积核做铺垫。

**图 1 · Unicone 土分类图**
- **功能**：复现 Eslami & Fellenius (1997) Unicone 分类图，以净锥尖阻力 $q_E$ 与侧摩阻力 $f_s$ 划分 5 个土类区（湿陷性-敏感性土 / 软黏土-软粉土 / 粉质黏土-硬黏土 / 粉砂-粉土 / 砂-砾石），是 CPT 资料的**经验分类法**代表。
- **公式**：净锥尖阻力 $q_E = q_t - u_2$（孔压修正后的有效锥尖阻力）；分类系数 $C_{se}\in\{0.08,0.05,0.025,0.01,0.004\}$ 对应 Zone 1～5，桩基承载力 $f_p = q_E\cdot C_{se}$；代表性锥尖阻力取影响区（$L-4D \sim L+2D$）的几何平均 $q_{Eg}=\exp[\overline{\ln q_E}]$。
- **代码**：`4_literature/unicone/unicone.py` → `plot_unicone_chart()`（`ZONE_COEFFICIENTS`、`curve_y3/y4/y5`、`get_zone()`）。
- **逻辑关系**：代表"老方案（经验法）"，与图 4 的"新卷积方案"形成对照。

**图 2 · Begemann fs–qc 图解法**
- **功能**：复现 Begemann (1969) 由 $f_s$–$q_c$ 关系图解求桩端阻力的折减系数法；左图为 fs–qc 图解法，右图为四种桩型（锥形木桩 / 45°桩尖预制混凝土桩 / 预制混凝土桩 / 开口钢管桩与工字钢桩）的折减系数曲线。
- **公式**：图解法主关系 $q_c = k\cdot f_s$（$k$ 为斜率，代表不同土类/土性，图中主控线 $q_c=0.05 f_s$）；折减系数 $\eta$（%）随 $q_c$ 变化，用于桩端阻力估算 $q_p = \eta\cdot q_c$。
- **代码**：`4_literature/begemann/begemann.py` → `parse_begemann_data()` + `plot_begemann_combined()`（读 `Begemann.xlsx`）。
- **逻辑关系**：代表"经验图解法"，进一步说明传统做法的工程来源与局限。

**图 3 · UWA-05 界面摩擦角**
- **功能**：UWA-05 法中砂土桩-土临界摩擦角 $\delta_f'$ 随平均粒径 $d_{50}$ 的变化，汇总 Jardine et al. (1992)、Shell UK 数据库、CUR (2001) 三条经验曲线。
- **公式**：经验关系 $\delta_f' = f(d_{50})$（对数横轴），三条曲线给出不同砂土 $d_{50}$ 下的临界界面摩擦角取值区间（约 $20°\sim40°$），用于桩侧摩阻力经验估算。
- **代码**：`4_literature/uwa05/uwa05.py` → `main()`（读 `UWA-05.xlsx`）。
- **逻辑关系**：代表"经验/数据库法"，是传统做法中用于桩基承载力参数的又一经验依据。

**图 4 · Hammer 感知/发展距离示意**
- **功能**：复刻 Hammer et al. (2022) 示意图，展示锥尖阻力 $q_c$ 与锥尖阻力变化率 $m$ 在层界面附近的过渡带，并标注**感知距离 $d_s$**（界面上方）与**发展距离 $d_d$**（界面下方）。
- **公式**：锥尖阻力变化率 $m_i = \dfrac{(q_{i+1}-q_i)/\Delta z_N}{q_{\text{avg}}}$，其中归一化步距 $\Delta z_N = (z_{i+1}-z_i)/d_c$、$q_{\text{avg}}=(q_{i+1}+q_i)/2$；过渡带由 $|m|>$ 阈值界定，感知/发展距离 $d_s=(z_{\text{int}}-z_{\text{before}})/d_c$、$d_d=(z_{\text{after}}-z_{\text{int}})/d_c$。
- **代码**：`4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py` → `compute_m()`、`get_transition_points()`、`sensing_developing()` + `plot_schematic_Hammer2022()`。
- **逻辑关系**：**承上启下的关键图**——它既是"卷积方案"的物理基础，又是本文方法非对称性（$d_s/d_d$ 非对称）的直接物理来源，直接引出图 5 的本文卷积核。

---

### 阶段② 本文卷积核（图 5）

**图 5 · 本文卷积核对比**
- **功能**：将本文方法非对称卷积核 $w=k_1\cdot k_2$（$\lambda=A\tanh[B(\rho-1)]$，取高比强度 $\rho=5$）与 Begemann(1969)、B&D2018、T&L2025 三种经典核按"锥尖归一"同框对比，凸显本文核在层界面处的**非对称**物理优势。
- **公式**：本文核 $w=k_1 k_2$，$k_1=\big[1/(|z'|/d)^3+1\big]^{2.5}$（$d$ 取 $d_s/d_d$），$k_2$ 见本文方案详述；对照核——Begemann 截断盒 $z'\in[-8,3.5]$ 内 $w=1$；B&D2018 $w=C_1w_2$；T&L2025 $w=w_1w_2$（均见方案详述 §5）。
- **代码**：`1_method/proposed_kernel_comparison.py`（调用 `methods/proposed.py` 的 `proposed_kernel()`、`methods/begemann.py`、`methods/bd2018.py`、`methods/tl2025.py`）。
- **逻辑关系**：是全文核心方法图，承接图 4 的非对称物理来源，向下为图 6～8 的敏感性分析、图 9～12 的标定验证提供方法对象。

---

### 阶段③ 参数敏感性（图 6～8）

**逻辑作用**：回答"核中每个量如何影响形状、影响范围与非对称性"，为超参数取值提供边界。

**图 6 · ρ 对核形状的影响**
- **功能**：扫描比强度 $\rho \in \{0.5, 1.0, 2.0, 6.0\}$，展示 $\rho$ 对归一化卷积核形状的影响（弱层 $\rho<1$ 点线、对称基准实线、强层虚线、饱和点划线）。
- **公式**：核形状 $w(z')=k_1(z')k_2(\rho)$，其中 $\lambda=\lambda(\rho)=A\tanh[B(\rho-1)]$ 逐点由 $\rho$ 推导（$lam=None$）；$\rho$ 越大 $|\lambda|$ 越大、$d_d/d_s$ 越不对称。
- **代码**：`5_parameter_analysis/rho_sensitivity.py` → `main()` 图 1（调用 `proposed_kernel()`）。
- **逻辑关系**：承接图 5，聚焦核形状随 $\rho$ 的演化。

**图 7 · ρ 对感知/发展距离的影响**
- **功能**：扫描 $\rho$，展示感知距离 $d_s$、发展距离 $d_d$（以桩径归一 $d/D$）随 $\rho$ 的变化，并附 $d_s/d_d$ 与 $\lambda$ 的公式说明框。
- **公式**：$d_s = d_0(1-b\lambda)$，$d_d = d_0(1+b\lambda)$，$d_0 = (z_{50}+5)/3.5$，$z_{50}=2+7.5\rho/\sqrt{35+(\rho-4)^2}$，$\lambda=A\tanh[B(\rho-1)]$。
- **代码**：`5_parameter_analysis/rho_sensitivity.py` → `main()` 图 2（`calculate_z50()`、`calculate_lambda_from_rho()`）。
- **备注**：文件名残留 "Z50" 为历史命名，实际内容是 $d_s/d_d$–$\rho$ 关系。
- **逻辑关系**：把图 5 的"形状"落实到"影响范围（$d_s/d_d$）"这一可量纲量，为图 10/11 的标定做铺垫。

**图 8 · 超参数 A/B 对 λ(ρ) 的敏感性**
- **功能**：扫描非对称系数 $\lambda=A\tanh[B(\rho-1)]$ 的幅度 $A\in\{0.5,1.0,1.3,2.0\}$ 与陡度 $B\in\{0.5,1.0,2.0\}$，展示两者对 $\lambda(\rho)$ 曲线形态的独立影响。
- **公式**：$\lambda(\rho)=A\tanh[B(\rho-1)]$——$A$ 控制饱和上限（$\lambda\to A$），$B$ 控制 $\rho=1$ 附近的过渡陡度；$|\lambda|\le A$ 天然有界。
- **代码**：`5_parameter_analysis/hyperparams_sensitivity.py`（临时改写 `methods/proposed.py` 模块级常量 `LAM_A/LAM_B`，跑完 `_restore()` 还原）。
- **逻辑关系**：为图 9～11 中"$\lambda$ 标定"的超参数取值（$A=1.3$、$B=1.0$、$b=0.5$）提供依据。

---

### 阶段④ 标定与验证（图 9～12）

**逻辑作用**：把方法落到真实实测数据，验证适用性并定量评估误差，同时用 Hammer 物理区间约束超参数。

**图 9 · Lehane (1994) 黏土场地验证**
- **功能**：用本文方法对 Lehane (1994) 黏土场地现场 CPTu 数据做 $q_c\to q_p$ 卷积预测，三个子图依次为 (a) 总锥尖阻力 $q_t$ 与孔压 $u_2$、(b) 不排水抗剪强度 $s_u$（Nke 法，对照室内实验）、(c) 预测 $q_p$ 对照现场实验桩端阻力区间，并给出 NRMSE / R² / MAE / Bias / Coverage 定量误差指标。
- **公式**：总锥尖阻力 $q_t = q_c + (1-a)u_2$（$a=0.632$）；不排水抗剪强度 $s_u = (q_t-u_2)/N_{ke}$，其中锥系数 $N_{ke}=(2/M+4/3)(1+\sqrt3\tan\delta_c)$（$M=1.17$、$\delta_c=28.5°$）；卷积 $q_p = \dfrac{\sum q_c w}{\sum w}$（$\lambda$ 逐点由 $\rho$ 推导）。
- **代码**：`5_parameter_analysis/validate_lehane.py`（读 `0Data/Lehane_1994/Lehane1994.xlsx`；卷积窗口 15× 锥径）。
- **逻辑关系**：首个"方法 vs 实测"验证图，与图 12 并列构成两条独立验证数据源。

**图 10 · λ 标定：非对称比 dd/ds 对照 Hammer 区间**
- **功能**：绘制本文模型非对称比 $d_d/d_s=(1+bA\tanh[B(\rho-1)])/(1-bA\tanh[B(\rho-1)])$ 随 $\rho$ 的变化，叠加 Hammer(2022) §6.1 报道的砂→黏经验区间 $[1,6]$，展示非对称幅度 $S=bA$ 与陡度 $B$ 的敏感性（一致性检验，非定量拟合）。
- **公式**：$d_d/d_s = \dfrac{1+bA\tanh[B(\rho-1)]}{1-bA\tanh[B(\rho-1)]}$；该比值仅依赖乘积 $S=bA$ 与陡度 $B$（$A$、$b$ 各自不可辨，仅乘积可辨）；饱和上限 $d_d/d_s=(1+S)/(1-S)$，当前 $S=0.65\to$ 上限约 4.71。
- **代码**：`5_parameter_analysis/lambda_calibration.py` → 图 1（`ratio_model()`）。
- **逻辑关系**：承接图 7/8，把 $d_s/d_d$ 与 Hammer 物理区间对齐，完成 $\lambda$ 的物理标定。

**图 11 · λ 标定：绝对 ds/dd 对照 Hammer 端元**
- **功能**：在当前参数（$A=1.3,B=1.0,b=0.5$）下绘制绝对感知/发展距离 $d_s$、$d_d$（单位 $d_c$）随 $\rho$ 的变化，并叠加 Hammer 黏土端元参考（$d_s\approx1$、$d_d\in[2,6]$）。
- **公式**：$d_s = d_0(1-b\lambda)$、$d_d = d_0(1+b\lambda)$，$d_0=(z_{50}+5)/3.5$，$\lambda=A\tanh[B(\rho-1)]$；端元——砂（$\rho=1$）$d_s\approx d_d\approx2\sim5\,d_c$（对称），黏土界面（$\rho=3$）$d_s\approx1\,d_c$、$d_d\approx2\sim6\,d_c$。
- **代码**：`5_parameter_analysis/lambda_calibration.py` → 图 2（`ds_dd()`）。
- **逻辑关系**：图 10 的姊妹图，一个看比值、一个看绝对距离，共同完成 $\lambda$ 标定的量化对照。

**图 12 · Zhang (2020) 变 ρ 桩端阻力验证**
- **功能**：用本文方法对 Zhang (2020) 变比强度数据做 $q_c\to q_p$ 卷积，扫描 $\lambda\in\{-0.5,0,0.5,2\}$ 生成预测区间，左图为预测区间 vs 实测 $q_p$ 传感器，右图为实测 $q_c$ 与 $q_p$；并给出均值预测与"本文默认（$\lambda$ 由 $\rho$ 推导）"的 NRMSE / R² 等指标。
- **公式**：卷积 $q_p(i)=\sum(q_c w)\cdot\Delta z$（积分归一化 $\int w\,\mathrm{d}z=1$）；$\lambda$ 固定扫描生成区间，本文默认 $lam=None$ 时 $\lambda=\lambda(\rho)$ 逐点推导。
- **代码**：`5_parameter_analysis/validate_zhang.py`（读 `0Data/2020_zhang/data.xlsx`；`compute_qp_variable_rho()`）。
- **逻辑关系**：与图 9 并列的第二验证数据源，验证 $\lambda$ 由 $\rho$ 逐点推导（$lam=None$）优于固定 $\lambda$ 扫描。

---

### 阶段⑤ 工程应用（图 13～15）

**逻辑作用**：把已验证的方法用于真实工程场景，演示其工程可用性与价值。

**图 13 · 65mm / 100mm 桩径 qp 预测**
- **功能**：对 65 mm、100 mm 两种桩径的真实 CPTu 数据做 $q_p$ 预测，左右子图分别对比 Begemann、本文方法、B&D2018、T&L2025 四种方法的预测曲线与实测 $q_p$（深度 3.0～5.0 m 局部放大）。
- **公式**：预测 $q_p = \dfrac{\int q_c\, w\, \mathrm{d}z}{\int w\, \mathrm{d}z}$（加权平均，与步距无关）；四种方法分别用各自核 $w$（Begemann 截断 / 本文 $k_1k_2$ / B&D2018 / T&L2025）。
- **代码**：`3_apply/predict_qp.py` → `run_visual_analysis()`（读 `0Data/T&L2025/qc_raw.xlsx`、`qp_65mm_raw.xlsx`、`qp_100mm_raw.xlsx`；调用 `methods/utils.py` 的 `smooth_data()` / `predict_qp()`）。
- **逻辑关系**：承接图 5 的多方法对比，落到真实桩径预测，验证本文方法在工程中的表现。

**图 14 · 分层土界面案例对比**
- **功能**：用合成理想分层土（强层 $q_c=200$ kPa / 弱层 $q_c=100$ kPa，界面 $z'=0$），对比本文方法、T&L2025、B&D2018 三种卷积核与解析解在层界面处的卷积行为；(a) 与 T&L2025 法对比，(b) 与 B&D2018 法对比，并标注桩尖位置（$z'=0$）。
- **公式**：解析解（tanh 过渡模型）——$r=q_{c,\min}/q_{c,\max}$、$\eta=0.96r^{0.64}$、$q_{c0}=q_{c,\max}\eta$、$a_S=0.7r^2+0.15$、$a_W=\min(a_S+0.4r,0.99)$；$z<0$ 侧 $q_c=q_{c0}+\tanh(a_S|z|)(q_{c,\max}-q_{c0})$，$z\ge0$ 侧 $q_c=q_{c0}-\tanh(a_W z)(q_{c0}-q_{c,\min})$。
- **代码**：`3_apply/case_layered_soil.py`（`analytical_tanh()` 解析解；调用 `methods/proposed.py`、`methods/tl2025.py`、`methods/bd2018.py`）。
- **逻辑关系**：介于"方法（图 5）"与"工程应用（图 13/15）"之间的桥梁——用受控合成数据剥离噪声，专门检验各方法在**层界面**处的非对称卷积效果。

**图 15 · Lehane 黏土案例 qp 卷积**
- **功能**：Lehane (1994) 黏土案例（原 Case1）的完整卷积演示，三个子图依次为 (a) $q_t$ 与 $u_2$、(b) 不排水抗剪强度 $s_u$、(c) 原始 $q_c$ 与预测 $q_p$ 对照现场试验桩端阻力区间。
- **公式**：与图 9 相同——$q_t=q_c+(1-a)u_2$、$s_u=(q_t-u_2)/N_{ke}$、卷积 $q_p=\dfrac{\sum q_c w}{\sum w}$（$\lambda$ 逐点由 $\rho$ 推导）。
- **代码**：`3_apply/case_lehane.py`（读 `0Data/Lehane_1994/Lehane1994.xlsx`）。
- **逻辑关系**：图 9（同源数据的定量验证版）的"工程案例演示版"，与图 13、图 14 共同构成工程应用小节。

---

## 3. 图间逻辑关系小结

1. **老 → 新**：图 1/2/3（经验法）暴露"取均值代表值"缺物理依据 → 图 4（Hammer）给出卷积物理基础与非对称概念。
2. **概念 → 方法**：图 4 的 $d_s/d_d$ 非对称 → 图 5 的本文非对称卷积核 $w=k_1\cdot k_2$。
3. **方法 → 参数**：图 5 的核 → 图 6（ρ→形状）、图 7（ρ→影响范围）、图 8（A/B→λ）厘清参数物理含义与边界。
4. **参数 → 标定验证**：图 6～8 的边界 → 图 10/11（对照 Hammer 区间定 λ）→ 图 9/12（真实数据定量验证）。
5. **验证 → 应用**：图 9～12 证明可用性 → 图 13（真实桩径）、图 14（分层土界面）、图 15（黏土案例）落地工程。

**数据/方法依赖（单一真相源）**：所有图统一调用 `methods/` 下的核函数与工具，不在脚本内重复定义公式——本文核 `proposed.py`，对照核 `begemann.py / bd2018.py / tl2025.py`，工具 `utils.py`（平滑/卷积），绘图格式 `plot_style.py`。

---

## 4. 代码索引（代码 → 图）

| 代码文件 | 生成的图（新编号） |
|:---|:---|
| 4_literature/unicone/unicone.py | 图 1 |
| 4_literature/begemann/begemann.py | 图 2 |
| 4_literature/uwa05/uwa05.py | 图 3 |
| 4_literature/hammer_2022/hammer_2022_sensing_developing_distance.py | 图 4 |
| 1_method/proposed_kernel_comparison.py | 图 5 |
| 5_parameter_analysis/rho_sensitivity.py | 图 6、图 7 |
| 5_parameter_analysis/hyperparams_sensitivity.py | 图 8 |
| 5_parameter_analysis/validate_lehane.py | 图 9 |
| 5_parameter_analysis/lambda_calibration.py | 图 10、图 11 |
| 5_parameter_analysis/validate_zhang.py | 图 12 |
| 3_apply/predict_qp.py | 图 13 |
| 3_apply/case_layered_soil.py | 图 14 |
| 3_apply/case_lehane.py | 图 15 |

### 核心算法库（被多图复用，非单独成图）

| 模块 | 职责 |
|:---|:---|
| methods/proposed.py | 本文方法卷积核（λ=A·tanh[B(ρ−1)]、z50、k2、ds/dd），单一真相源 |
| methods/begemann.py | Begemann (1969) 核 |
| methods/bd2018.py | Boulanger & DeJong (2018) 核 |
| methods/tl2025.py | Tian & Lehane (2025) 核 |
| methods/utils.py | 数据平滑 `smooth_series/smooth_data`、预测引擎 `predict_qp` |
| methods/plot_style.py | 统一绘图格式（set_style / save / apply_base_style / label_panel） |

---

## 5. 卷积方法底稿与辅助图（不计入正式编号）

| 文件 | 代码文件 | 说明 |
|:---|:---|:---|
| 00_卷积方法/1BD2018/1_Fig_BD2018_engineering_kernel.svg | 1_method/plot_bd2018_kernel.py | B&D2018 工程版卷积核（5 个 ρ 值），早期核示意 |
| 00_卷积方法/1BD2018/2_Fig_BD2018_reproduction.svg | 1_method/reproduce_bd2018.py | 复现 B&D2018 原文 Fig.5：合成剖面（强层 5/10/20/60 d_c，qt=100）正演-反演闭环，1×3 叠绘 |
| 00_卷积方法/2TL2025/Comparison_Kernel.svg | 1_method/plot_tl2025_kernel.py | T&L2025 与 B&D2018 核对比（ρ=1） |
| 6_method_analysis/Chapter3_Figure_Logic.svg | （手工 SVG，无脚本） | 五阶段叙事链示意图（旧版，图文件名已过时，建议按本文档更新） |

> 注：原 `1_method/run_bd2018_inverse.py`、`run_tl2025_inverse.py` 及其输出（`qc_inverse_plot.svg`、`qc_inverse_output.xlsx`）已于 2026-10-20 移除。原因是其唯一输入 `0Data/T&L2025/qc_raw.xlsx` 无任何来源记录，不宜作为论文依据。正/反滤波函数本身仍保留在 `methods/bd2018.py` 与 `methods/tl2025.py` 中，可随时用于合成剖面的正演—反演闭环验证。

---

## 6. 附录：旧编号 → 新编号对照

| 旧 Fig | 新编号 | 变更说明 |
|:---:|:---:|:---|
| Fig01 | 图 1 | 序号顺延 |
| Fig02 | 图 2 | 序号顺延 |
| Fig03 | 图 3 | 序号顺延 |
| Fig04 | 图 4 | 序号顺延 |
| Fig05 | 图 5 | 序号顺延 |
| Fig06 | — | 原跳号，未启用 |
| Fig07 | 图 6 | 前移 1 位 |
| Fig08 | 图 7 | 前移 1 位 |
| Fig09 | — | 原 ρ–k2 图已删除，跳号消除 |
| Fig10 | 图 8 | 前移 2 位 |
| Fig11 | 图 9 | 前移 2 位 |
| Fig12 | 图 10 | 前移 2 位 |
| Fig13 | 图 11 | 前移 2 位 |
| Fig14 | 图 12 | 前移 2 位 |
| Fig15 | 图 13 | 前移 2 位 |
| Fig16_17 | 图 14 | 合并图（原 Fig16+Fig17），前移 3 位 |
| Fig18 | 图 15 | 前移 3 位 |
