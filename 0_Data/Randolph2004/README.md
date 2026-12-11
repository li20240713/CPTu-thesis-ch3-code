# Randolph & Hope (2004) — 正常固结高岭土离心机 CPTu 实测剖面

来源：`0_Data/otherdata/2026_CEM_CPT_Pile/Validation_Randolph2004/`
（Randolph & Hope, 2004，"Effect of cone velocity on cone resistance and
excess pore pressures"，Osaka 会议论文；数字化自论文 Fig.3，由 CEM-CPT-Pile
投稿配套 `.mat` 导出，2026-10-25；材料与尺寸口径 2026-10-26 按原文 PDF 核正）。

## ⚠ 材料与尺寸（2026-10-26 按原文核正，推翻本 README 旧表述）

* 土料是**正常固结 Speswhite 高岭土**：泥浆制备、分级固结，**均匀无层**。
  旧版"含粉土/黏土互层、层界面过渡形态可检验薄层响应"的说法**不成立**
  （Burswood 黏土属于 Chung2006 目录下 Low 2011 的材料，此前串档）。
* 模型锥 **10 mm**，离心机 **100 g**，原型深度标尺 = 100 × 模型 ⇒
  **原型锥径 D = 1.0 m**（原文自证："50 mm, equivalent to 5 m for the
  model 10 mm diameter cone"；CEM-CPT-Pile 的 `.m` 用 `B_Probe=0.01*100=1.0 m`）。
* 原文关键参数：γ = 16.5 kN/m³、γ_w = 9.81 kN/m³、s_u/σ′_v = 0.185
  （Stewart, 1992）、N_kt = 14、q_net 稳态梯度 **16.7 kPa/m**；
  锥阻力需贯入约 **5 倍锥径**才恢复稳态梯度。

| 文件 | 内容 | 列 |
|---|---|---|
| `randolph2004_qnet.csv` | 净锥尖阻力 q_net 剖面 | `depth_m`（原型深度 m，0–16）, `qnet_kPa` |
| `randolph2004_delta_u.csv` | 锥肩孔压 Δu 剖面 | `depth_m`, `delta_u_kPa` |

## 在本文方法中的定位

* **无桩端阻力**，不能用于 qp 预测验证。
* **均匀近线性剖面 ⇒ 核不可辨识**：把本文核施加于该剖面的偏差仅
  RMSE 1.35 kPa（占均值 1%），故它不能检验核的形状与尺度。
* 正确用途（已落地）：
  * `5_parameter_analysis/clay_randolph2004_cpt.py` — 剖面展示 + 卷积预测（演示"均匀
    剖面上核≈恒等"，并声明双重平滑口径）；
  * `3_apply/Randolph2004_thinlayer.py` — 以其拟合基线为母本的**薄层注入
    半合成对照实验**（本文核 / CEM 高斯型核 / B&D2018 核）。

⚠ 使用前须确认引用许可（第三方未刊投稿配套材料的数字化导出）。
