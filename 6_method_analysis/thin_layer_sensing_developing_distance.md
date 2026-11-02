# 薄层探测：锥尖阻力变化率 m 与感知/发展距离

> 参考论文：Hammer H.B., Nordal S., L'Heureux J.-S., Skrede H. (2022).
> *Thin-layer detection from the cone resistance rate of change.*
> Cone Penetration Testing 2022 – Gottardi & Tonni (eds). DOI: 10.1201/9781003308829-61

本文档汇总论文中 **m 参数**、**感知距离 (sensing distance)** 与 **发展距离 (developing distance)** 的定义、变量含义与计算方式，供代码实现与论文写作直接引用。

---

## 1. 概念定义

- **特征锥尖阻力 (characteristic cone resistance)**：只反映单一均质土层、不受邻层影响时的锥尖阻力值。
- **过渡效应 (transition effects)**：在层界面附近，实测锥阻偏离特征阻力的现象，由锥头几何及上下层刚度/强度差异引起。
- **感知距离 `d_s` (sensing distance)**：锥尖**尚未到达**层界面、但阻力已开始受下卧层影响的范围（界面**上方**，锥尖逼近时"向前感知"）。论文操作定义：*m 改变符号处到层界面的距离*。
- **发展距离 `d_d` (developing distance)**：锥尖**穿过**界面后，阻力逐步演化到下卧层特征阻力的范围（界面**下方**）。论文操作定义：*界面到阻力发展到位（m 回落至 ~0）的距离*。
- **薄层效应 (thin-layer effect)**：当薄层厚度 `< d_s + d_d` 时，实测极值达不到该层特征阻力。

---

## 2. 锥尖阻力变化率参数 m

### 2.1 公式（Boulanger & DeJong, 2018；本文采用）

```latex
m_i = \frac{\dfrac{q_{i+1}-q_i}{\Delta z_N}}{\dfrac{q_{i+1}+q_i}{2}}
    = \frac{2\,(q_{i+1}-q_i)}{(q_{i+1}+q_i)\,\Delta z_N}
```

等价单行式（代码实现用）：

```text
m[i] = 2 * (q[i+1] - q[i]) / ( (q[i+1] + q[i]) * ( (z[i+1]-z[i]) / d_c ) )
```

### 2.2 变量含义

| 符号 | 含义 | 单位 | 来源 |
|------|------|------|------|
| `q[i]`, `q[i+1]` | 相邻两测点锥尖阻力（qc 或 qt 皆可） | MPa | CPT 原始 |
| `z[i]`, `z[i+1]` | 相邻两测点深度（递增） | m | CPT 原始 |
| `d_c` | 锥头直径 | m | 探头规格（10 cm² 锥 → `d_c ≈ 0.0357 m`） |
| `Δz_N` | 以锥径归一化的竖向间距，`Δz_N = (z[i+1]-z[i]) / d_c` | 无量纲 | 计算 |
| `Δq` | 阻力增量，`q[i+1] - q[i]` | MPa | 计算 |
| `q_avg` | 两测点平均阻力，`(q[i+1]+q[i])/2` | MPa | 计算 |
| `z_mid[i]` | m[i] 赋值的深度，`(z[i]+z[i+1])/2` | m | 计算 |
| `m[i]` | 锥尖阻力相对变化率 | 无量纲 | 输出 |

> 说明：分子 `Δq/Δz_N` 为以锥径归一化的阻力变化率；除以平均阻力后变为**相对**变化率，可突出弱土层的过渡效应。

---

## 3. 感知距离 d_s 与发展距离 d_d

### 3.1 公式

```latex
d_s = \frac{z_{\mathrm{int}} - z_{m=0}^{\;(\text{上})}}{d_c}
\qquad
d_d = \frac{z_{m=0}^{\;(\text{下})} - z_{\mathrm{int}}}{d_c}
```

| 符号 | 含义 | 单位 |
|------|------|------|
| `z_int` | 层界面深度 | m |
| `z_{m=0}^{(上)}` | m 在界面**之上**穿越零（变号）的深度 | m |
| `z_{m=0}^{(下)}` | m 在界面**之下**回落到零的深度 | m |
| `d_s`, `d_d` | 感知 / 发展距离，以锥径 `d_c` 倍数给出（如 5.1 d_c） | 无量纲 |

### 3.2 典型数值（本仓库唯一口径，单位 d_c）

> ⚠ **本小节是关于 Hammer (2022) 距离取值的唯一真相源。**
> `methods/prop_kernel.py` 的 docstring 与 `chapter3_figure_logic.md/.html` 的图 4 一律引用此处，
> **不得另立数值**（库内曾出现"砂 2–5"与"砂 2–3"、"黏 d_d 2–6"与"黏 4–6"并存，已统一）。

**论文推荐句（§6.1，写论文引这句）**：

> "While penetration in sands exhibit an almost equal sensing- and developing distances, there
> are large differences in clays. In clays, the sensing distance appear to typically be about
> **one cone diameter** in front of the cone tip, while the developing distance are **up to six
> times the amount**."

**分情形实测值**：论文**没有距离汇总表**（Table 1 只是试验来源与锥径表），数值散见 §5.1–5.4。

| 层序情形 | 来源 | `d_s` | `d_d` |
|---|---|---|---|
| 砂 密→松 | Tehrani (2017) | 5.1 | 2.2、2.4 |
| 砂 松→密 | Tehrani (2017) | 2.8、3.0 | 3.8、3.9 |
| 砂中夹薄黏层（围砂） | §5.4 总结值 | **2–3** | **2** |
| 厚砂→黏（界面之上） | §5.3 / Młynarek | 2–3（另测 5–6） | — |
| 黏 软→硬 | Wang (2019) | ≈1 | **≈2** |
| 黏 硬→软 | Wang (2019) | ≈1 | **4–6** |
| 黏→砂（界面下为砂） | §5.3 | ≈1（黏侧） | ≈3（砂侧） |

**归纳口径（各处统一使用）**：

- **砂**：`d_s ≈ d_d ≈ 2–3 d_c`（近对称）。Tehrani 密→松的 `d_s = 5.1 d_c` 是**单个极端试验，
  不作推荐值**——此前"砂 2–5 d_c"的写法即由该极值与总结值并集而来，**已废**。
- **黏土**：`d_s ≈ 1 d_c`（极短，就在锥尖前方），`d_d ≈ 2–6 d_c`（明显更长）。
- ⚠ **关键条件（写作不得省略）**：黏土的 `d_d` 长值**只出现在贯入下卧软层时**（硬→软 4–6 d_c）；
  软→硬仅有 ≈2 d_c。故"黏土下侧更长"不是黏土的固有属性，而是**层间刚度比驱动的过渡长度**。
  此不对称性才是"砂中薄黏层"与"黏中薄砂层"薄层效应差异的根源。

### 3.3 与本文 η 的关系（数值不可照搬）

- 若直接取 `η = d_s/d_d`：砂 0.7–1.5（近 1）；黏土 ≈1/4（硬→软）至 1/6（§6.1 上限）。
- **但本文核是归一化的加权平均（Σw = 1）**：窗口一旦不对称，加权质心即偏离桩端，
  在线性剖面上必产生一阶矩偏置 `δ = μ₁·(dq/dz)/q̄`，`μ₁ = 0.2603(1−η)D`。
  而 Hammer 的 `d_d` 是"贯入多久才读到下卧层特征阻力"的过渡长度，**两者不是同一个量**。
- **实证否决**：在 Randolph (2004) 均匀 NC 高岭土剖面上（相对梯度 12.4%），
  `η = 1/6` 将系统性**高估 5.4%**；实测 `η = 1` 处偏差仅 **+0.04%**（RMSE 1.5 kPa）。
  ⇒ 照搬 Hammer 的 1:6 会被数据直接否掉。
- **结论**：本文 `η = 1` 的依据是**线性保持性（无偏性）**，不是 Hammer 的比例。
  论文须明确这一点，否则审稿人极易追问"Hammer 说黏土 1:6，你凭什么 1:1"。
- **尺度与术语**：Hammer 是**锥径 `d_c` 尺度**的薄层量，本文是**桩径 `D` 尺度**；二者同名同层级
  但不同尺度，同现时须加下标区分（如 `d_{s,pile}` 与 `d_{s,cone}`）。
- 依据图件：`2Output/04_标定与验证/Fig_clay_randolph2004_cpt_linearity.svg`，
  脚本 `5_parameter_analysis/clay_randolph2004_cpt_linearity.py`。
- 相关存档实验（薄层注入半合成，**未成图**）：见 `chapter3_figure_logic.md` §6.1——
  本文核窗口总跨度 `1.585(1+η)D`（η=1 时 3.17 D）与 ξ_max 处硬截断（权重由 0.133 突降为 0），
  是核的已知物理缺陷，须在"局限性"节声明。

---

## 4. 符号约定（界面判定）

- 下行遇阻力**下降**（上硬下软，如砂→黏）：m 在界面之上为**负**，负极值 ≈ 顶界面 → 取 `m < -0.4` 判顶界。
- 下行遇阻力**上升**（上软下硬，如黏→砂）：m 在界面之上为**正**，正极值 ≈ 底界面 → 取 `m ≥ +0.5` 判底界。
- 薄层修正后，以 `m > 0.1` 作为存在界面的初判阈值。

---

## 5. 计算流程（伪代码）

```text
输入: z[N] 深度数组, q[N] 阻力数组, d_c 锥径, z_int 界面深度

# --- 1) 计算 m 序列 ---
for i in 0 .. N-2:
    dz      = z[i+1] - z[i]
    dzN     = dz / d_c
    dq      = q[i+1] - q[i]
    q_avg   = (q[i+1] + q[i]) / 2
    m[i]    = (dq / dzN) / q_avg
    z_mid[i]= (z[i] + z[i+1]) / 2

# --- 2) 在 z_int 之上找 m 穿越零的深度 z0_before ---
取相邻 m 异号且位于 z_int 之上的一对, 线性插值得到 z0_before

# --- 3) 在 z_int 之下找 m 回到零的深度 z0_after ---
取相邻 m 异号且位于 z_int 之下的一对, 线性插值得到 z0_after

# --- 4) 归一化距离 ---
d_s = (z_int   - z0_before) / d_c
d_d = (z0_after - z_int)    / d_c

输出: m[], z_mid[], d_s, d_d
```

---

## 6. Python 参考实现

```python
import numpy as np

def compute_m(z, q, d_c):
    """返回 m 序列及对应的赋值深度 z_mid。"""
    z = np.asarray(z, float)
    q = np.asarray(q, float)
    dz   = np.diff(z)
    dzN  = dz / d_c
    dq   = np.diff(q)
    qavg = (q[:-1] + q[1:]) / 2.0
    m    = (dq / dzN) / qavg
    z_mid = (z[:-1] + z[1:]) / 2.0
    return m, z_mid

def zero_cross_depth(z_mid, m, side, z_int):
    """在 z_int 之上(side='above')或之下(side='below')线性插值 m 穿越零的深度。"""
    z_mid = np.asarray(z_mid, float)
    m = np.asarray(m, float)
    for k in range(len(m) - 1):
        if m[k] == 0.0:
            zc = z_mid[k]
        elif m[k] * m[k+1] < 0:           # 异号 -> 穿越零
            zc = z_mid[k] + (0 - m[k]) * (z_mid[k+1] - z_mid[k]) / (m[k+1] - m[k])
        else:
            continue
        if side == 'above' and zc <= z_int:
            return zc
        if side == 'below' and zc >= z_int:
            return zc
    return np.nan

def sensing_developing(z, q, d_c, z_int):
    m, z_mid = compute_m(z, q, d_c)
    z0_before = zero_cross_depth(z_mid, m, 'above', z_int)
    z0_after  = zero_cross_depth(z_mid, m, 'below', z_int)
    d_s = (z_int - z0_before) / d_c
    d_d = (z0_after - z_int) / d_c
    return m, z_mid, d_s, d_d
```
