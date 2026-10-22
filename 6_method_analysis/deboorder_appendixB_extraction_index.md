# de Boorder (2019) 附录 B 数据提取索引

> 目标论文：de Boorder, M. (2019). *Development of a new CPT averaging technique and review of existing
> CPT based methods for the calculation of total pile capacity*. TU Delft MSc thesis.
> PDF 已存于 `.workbuddy/tmp_deltares/deboorder2019.pdf`（100 页，开放获取）。
>
> **提取对象分两类**：
> ① **qb 实测点**——每个试验只有 **1 个桩端标高处的单值**（图中彩色圆点，数值已直接标注在图例里，无需数字化曲线，直接抄图例即可）；
> ② **CPT 剖面曲线**——需要逐点数字化（WebPlotDigitizer 等工具）。
>
> 注意：论文正文页码与 PDF 页码相差 8（正文 p.59 = PDF p.67）。下表统一给 **PDF 页码**。

## 一、qb 实测点汇总（共 17 个值，全部可直接从图例抄录）

| # | 试验 | 图号 | PDF 页 | qb (MPa) | 桩端标高 (m NAP) | 备注 |
|---|------|------|--------|----------|------------------|------|
| 1 | TNO pile 01 (1993) | **Fig B.3** | p.69 | **6.82** | −19.50 | 方形混凝土桩 b=0.29 m，桩长 18.25 m |
| 2 | TNO pile 02 (1993) | **Fig B.4** | p.69 | **5.95** | −19.50 | 同上，αp=0.45–0.6 |
| 3 | CIAD (1979) | **Fig B.6** | p.71 | **10.11** | −21.80 | 方形混凝土桩 b=0.40 m；**桩身一侧曾损坏**，谨慎使用 |
| 4 | ESOPT II (1982) | **Fig B.8** | p.73 | **9.38** | −13.00 | 方形混凝土桩 b=0.25 m；论文正文另给 Qb=700±50 kN |
| 5 | Kruithuisweg I (1982) | **Fig B.10** | p.75 | **2.57** | −12.2 | 钢管桩 D=0.355 m，同一根桩 5 次逐次压入 |
| 6 | Kruithuisweg II | 同上 | p.75 | **7.78** | −18.0 | |
| 7 | Kruithuisweg III | 同上 | p.75 | **7.22** | −20.0 | |
| 8 | Kruithuisweg IV | 同上 | p.75 | **7.20** | −22.0 | |
| 9 | Kruithuisweg V | 同上 | p.75 | **6.50** | −24.0 | |
| 10 | Pigeon River 闭口桩 (2003) | **Fig B.14** | p.77 | **8.75** | −6.87 (相对地面) | 钢管桩 D=0.356 m，Paik et al. (2003) |
| 11 | Pigeon River（含残余荷载） | 同上 | p.77 | **10.96*** | −6.87 | * = 含残余荷载修正 |
| 12 | Marshall County (2017) | **Fig B.17** | p.79 | **9.35** | −15.42 (相对地面) | 钢管桩 D=0.356 m，Han et al. (2017)，**多层粉砂互层** |
| 13 | Marshall County（含残余荷载） | 同上 | p.79 | **12.36*** | −15.42 | |
| 14 | Port of Rotterdam 桩 01 (2019) | **Fig B.18** | p.81 | **9.99** | −32.00 | 方形混凝土桩 D=0.450 m，桩长 36 m，光纤应变 |
| 15 | Port of Rotterdam 桩 01（含残余） | 同上 | p.81 | **14.70*** | −32.00 | |
| 16 | Port of Rotterdam 桩 02 | 同上 | p.81 | **11.63** | −32.00 | |
| 17 | Port of Rotterdam 桩 02（含残余） | 同上 | p.81 | **16.35*** | −32.00 | 4 根试验桩中 1 根未达破坏、1 根承载力异常偏低，均未采用 |

## 二、需数字化的 CPT 剖面曲线（约 14 条）

| 图号 | PDF 页 | CPT 曲线 | 对应 qb 点 | 说明 |
|------|--------|----------|-----------|------|
| **Fig B.3** | p.69 | 1 条 | TNO 01 | CPT 打在桩位正上方（15 条 CPT 中选取） |
| **Fig B.4** | p.69 | 1 条 | TNO 02 | 同上 |
| **Fig B.6** | p.71 | 1 条 | CIAD | 曲线在 −16 m 附近有显著 qc 峰值（~130 MPa? 缩轴），注意量程 |
| **Fig B.8** | p.73 | 1 条 | ESOPT II | 桩端特意选在 qc 下降段，预测难度大；CPT 距桩 2 m |
| **Fig B.10** | p.75 | **3 条**（C9 / D6 / F8） | Kruithuisweg I–V | **同一场地 3 条 CPT 对 5 个深度的 qb**，与 Lehane 1994 数据结构同型；CPT–桩位平面图见 Fig B.11 |
| **Fig B.14** | p.77 | 1 条 | Pigeon River | 均一细砂，qc 最大 ~20 MPa |
| **Fig B.17** | p.79 | 1 条 | Marshall County | **分层介质密实—密实粉砂**，qc 达 45 MPa，适合做分层土案例 |
| **Fig B.18** | p.81 | **5 条**（CPT501–505） | PoR 桩 01/02 | 砂+黏土互层；CPT–桩位平面图见 Fig B.19（间距 3.1/1.5/2.2 m） |

辅助图（不用数字化）：Fig B.11（Kruithuisweg 场地平面）、Fig B.19（PoR 场地平面）、
Fig B.1/B.2/B.5/B.7/B.9/B.13/B.16（应变计荷载分配折线，仅 3–9 个测点深度）、
Fig B.12/B.15（桩体仪器布置示意）。

## 三、原始文献对照（图中数据的上游出处）

| 试验 | 原始文献 | 开放性 |
|------|----------|--------|
| Kruithuisweg I–V | Kruizinga, J. (1989). *Bearing capacity of a test pile compared with predictions from pressuremeter rules*. ISSMGE 在线库 `1989_02_0095.pdf` | 开放 PDF，含 CPT 图、打桩记录、载荷-沉降 |
| Pigeon River | Paik, K., Salgado, R., Lee, J., Kim, B. (2003). *Behavior of open- and closed-ended driven piles in loose sand*. JGGE 129(2) | 期刊，需订阅 |
| Marshall County | Han, F., Prezzi, M., Salgado, R., Zaheer, M. (2017). *Axial resistance of closed-ended pipe piles driven in multi-layered soil*. JGGE 143(1) | 期刊，需订阅 |
| Port of Rotterdam | Matic, P., de Nijs, R., de Vos, S., Roubos, A. (2019) Deltares 报告 | 不公开 |
| TNO 01/02、CIAD、ESOPT II | Grondmechanica-Delft 内部报告（1979/1982/1993） | 不公开 |

## 四、提取操作建议

1. **qb 点不需要数字化**——17 个值全部印在图例文字里（本表已抄录），直接建 CSV。
2. **CPT 曲线数字化顺序**：优先 Kruithuisweg Fig B.10（3 条曲线、5 个 qb、尺度效应显著，
   与 `0Data/Lehane_1994` 结构同型，可直接套用现有验证脚本）；其次 Marshall County Fig B.17（分层土，
   可替换/补充 `3_apply/case_layered_soil.py` 的界面案例）。
3. 横轴均为 qc (MPa)，纵轴深度 (m NAP，向下为正)；Pigeon River / Marshall 纵轴为相对地面。
   数字化后需换算到统一基准（注意 NAP 与地面基准的差别，各试验地面标高见 PDF p.67–80 的
   "Pile information"）。
4. Kruithuisweg 的 qb 显著低于 qc（2.57–7.78 vs 15–25 MPa），是**尺度效应**的强案例，
   与本文 d_c=0.0357 m 的卷积方法正好配套。
5. 引用格式建议：数据经 de Boorder (2019) 附录 B 转引，最终溯源 Kruizinga (1989) /
   Paik et al. (2003) / Han et al. (2017)。
