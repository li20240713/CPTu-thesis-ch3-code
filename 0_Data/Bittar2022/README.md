# Bittar (2022) — UWA Shenton Park 风积砂场地模型桩（桩端阻力验证）

## 1 来源

| 项 | 内容 |
|---|---|
| 文献 | Bittar E, Lehane BM 等 (2022), *Application of a new qc averaging approach for end bearing of driven piles in sand* |
| 原始材料 | `0_Data/otherdata/2026_CEM_CPT_Pile/CPT_PILE_Bittar2022/`（他人 JGGE 投稿配套数据，含论文 PDF、`Bittar2022_Fig3.mat`、原始 MATLAB 脚本 `CPT_PILE_Bittar2022_v4.m`） |
| 本目录文件 | `Bittar2022_Fig3.mat` — 该文 Fig. 3 的数字化的 qc 剖面与模型桩桩端阻力实测（原样拷贝，未改动） |
| 用途 | 本文方法的**砂土小尺度（65 mm 模型桩）检验**，检验核的尺度律在缩尺条件下是否仍成立 |

## 2 数据文件变量

`.mat` 中每个变量为 `(N, 2)` 数组，**第 1 列 = 数值，第 2 列 = 深度 z (m)**（源自原始 MATLAB 脚本第 12–15 行注释）。

| 变量 | 形状 | 含义 | 单位 | 尺度 |
|---|---|---|---|---|
| `Bittar2022_qc` | 67×2 | 锥尖阻力 qc 剖面 | MPa | 锥 B = 35.6 mm |
| `Bittar2022_qp` | 55×2 | 模型桩桩端阻力 qp（连续贯入记录） | MPa | 桩 B = 65 mm |
| `Bittar2022_qp_BD2018` | 36×2 | 该文按 Boulanger & DeJong (2018) 算的 qp 对比曲线（本仓库未使用） | MPa | 同上 |

- qc 剖面深度范围 **0.117–2.999 m**；qp 剖面深度范围 **0.093–2.886 m**。
- 与 Kou2018 不同：本场地实测 qp 是**沿贯入深度的连续记录**（55 点），不是离散的几个桩端停置点，
  因此预测-实测对比按「曲线对曲线」逐点配对，n = 55（不是桩数）。
- 另有一份 `Bittar2022_Fig3_R1.mat`（同目录未拷贝的修订版），其 `Bittar2022_qc` / `Bittar2022_qp`
  与 Fig3.mat **逐点相同**，仅额外附带 `Average15D`、`BD2018` 两条文献对比曲线——本仓库不需，
  故只用 Fig3.mat。

## 3 场地与参数

- 场地：University of Western Australia（UWA）**Shenton Park** 现场试验站，6 m 厚**风积砂（aeolian sand）**沉积，
  论文中的模型桩试验段取上部约 3 m。水位在试验深度以下（源 .m 取 σ′ᵥ = σᵥ，不扣孔压）。
- γ = **16.7 kN/m³**（源 .m `rhow = 1670 kg/m³`，即 σᵥ = 16.7·z kPa）。
- φ 反演（源 .m）：Robertson & Cabal (2015)，`φ = 17.6 + 11·log₁₀(Qtn)`，n = 0.5、pₐ = 101 kPa。
- 场地整体为**干净砂剖面**，qc 主体 0.5–7 MPa（上部 1 m 内 0.06–2 MPa 偏松）。

## 4 使用口径

- 预测：`3_apply/sand_bittar2022_cpt_pile.py`，六方法对比 + 本文 χ(z) 变体，χ = η = 1 为无参数基线，α = 0.70。
- 重采样：qc 数字化点稀疏（67 点 / 2.9 m），先线性插值到 Δz = D/40 = 1.6 mm（下限取 2 mm），
  仅为满足核窗口内 `min_points=5` 的门槛，不引入新信息。
- σ′ᵥ：γ = 16.7 kN/m³ 线性，不扣孔压（与源 .m 一致）。
- ⚠ 尺度提示：D = 65 mm 远小于工程桩，本文核的窗口按 D 缩放后仅 ±0.1 m 量级，
  该案例主要检验**尺度律**，不能代替足尺砂土场地的验证。
