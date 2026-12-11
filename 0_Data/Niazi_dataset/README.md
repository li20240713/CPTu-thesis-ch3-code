# Qb98 数据集：98 根桩的 CPT/CPTu 剖面、桩基承载力与土层资料

## 1. 数据集概述

- **用途**：基于 CPT 的打入桩竖向承载力（端阻 Qb）新方法研究与预测。
- **范围**：筛选后保留 **98 根受压桩**（剔除抗拔桩与 Qb=0 桩），每根桩均建立「桩 ↔ CPT/CPTu 剖面 ↔ 土层」三级关联，关联字段直接写在 `piles_Qb98.csv` 中。
- **构成**：
  - NIAZI 数据集（Niazi 博士论文附录 E，Table E.1）：95 根桩、54 个场地（PDF 场地号），CPT 剖面由论文插图数字化得到；
  - SELF 数据集（独立工作簿）：3 根桩（SPB、USPB1、USPB2，巴西 São Paulo），CPT 为 Excel 原始数据，土层为工作簿分层记录。
- **Qb 来源**：实测 70 根（静载试验反算：实测端阻，或 Qm−Qs）；多方法均值 28 根（Davisson、French w/d=10%、Chin-Kondner 等方法平均）。
- **配套文件**：数字化管线 `scripts/digitize_pdf_cpt.py`、构建脚本 `scripts/build_qb98_dataset.py`，上游数据在 `output/02_site_pile_master/`。

## 2. 文件结构

```
qb98_dataset/
├── piles_Qb98.csv                    # 98 根桩主表（含全部关联字段，见 §3）
├── cpt_profiles/
│   ├── niazi_pdf/                    # 54 个 PDF 数字化剖面 site*.csv（NIAZI 桩）
│   │     列：depth_m, qt_MPa, fs_kPa, u2_kPa, vs_m_s（空值=图中无该曲线）
│   └── excel/                        # 3 份 Excel 原始 CPT（SELF 桩）
│         列：depth_m, qc_MPa, fs_kPa, u2_kPa
├── soil_data/
│   ├── site_soil_types.csv           # NIAZI 场地土类（Table E.1，仅土类描述、无分层）
│   └── excel_site_layers.csv         # NO.40/NO.67/NO.68 三场地分层（sheet, layer_no, 深度, 土类）
└── README.md
```

## 3. 主表 `piles_Qb98.csv` 字段说明

| 字段 | 含义 |
|---|---|
| dataset | NIAZI（论文 PDF）或 SELF（工作簿） |
| pile_id | 桩编号（如 AIT 5、PRB '07、SPB） |
| site_key | 场地号：NIAZI 为 PDF 场地号（50/59 场地拆分 50A/50B、59A/59B）；SELF 为工作簿 NO.xx |
| site_name | 场地名称与位置 |
| pile_type / L_m / D_m | 桩型、桩长 (m)、桩径 (m)（H 桩为截面规格） |
| installation / loading_mode | 沉桩方式 / 加载模式（全部为受压 D） |
| Qmax_kN / Qm_kN / Qs_kN / Qb_kN | 极限荷载、总承载、侧阻、端阻 (kN) |
| Qb_source | 实测 / 方法均值 |
| **cpt_file** | **桩关联的 CPT 剖面文件（相对本目录路径）** |
| cpt_depth_max_m | 该 CPT 最大深度 (m)；SELF 桩未填（见 cpt 文件本身） |
| tip_qt/fs/u2/vs | **桩端深度 L 处**由 CPT 线性插值得到的锥尖阻力 (MPa)、侧阻 (kPa)、孔压 (kPa)、波速 (m/s) |
| soil_source | 土层资料类型：场地土类（无分层）或分层 |
| site_soil_types | 场地土类描述（SELF 桩此处为分层摘要） |
| bearing_layer / bearing_layer_src | 持力层土类及其出处（含桩端所在的层号与深度范围；仅 SELF 3 桩有分层可判） |

## 4. 场地信息（NIAZI，54 个 PDF 场地）

| 场地号 | 名称与位置 | 土类 | CPT 类型 | 桩数 | 参考 |
|---|---|---|---|---|---|
| 1 | Asian Institute of Technology (AIT) Test Site, Rangsit, near Bangkok, Thailand | Soft to stiff clay | SCPTu | 1 | Brand et al. |
| 3 | Blessington, Ireland | Heavily overconsolidated glacially derived very dense fine sand | SCPT | 2 | Gavin & O’Kelly |
| 4 | Boom Clay Site, Sint Kathelijne-Waver, Belgium | Stiff fissured clay | SCPT | 5 | Mengé |
| 7 | Canadian Geotechnical Test Site, South Gloucester, ON, Canada | Soft sensitive (Champlain Sea) clay | SCPTu | 1 | Miller |
| 8 | Canons Park, North London, UK | Weathered London clay | SCPTu | 2 | Powell and Lunne |
| 10 | CNN International Blvd. Viaduct, Atlanta, GA, USA | Piedmont residual silt and sand grading to partially weathered rock of Piedmont Geology | SCPTu | 1 | Ahrens et al. |
| 11 | Cooper River Bridge on HW 17, Charleston site, SC, USA | 20 m of loose sand and soft clay overburden underlain by stiff calcareous Cooper Marl (sandy clay) | SCPTu | 4 | Ahren et al. |
| 12 | Cooper River Bridge on HW 17, Mount Pleasant site, SC, USA | 14 m of clayey sand and sandy clay over stiff calcareous Cooper Marl (sandy clay) | SCPTu | 4 | Ahren et al. |
| 14 | Dunkirk, Northern Coast of France | Dense to very dense sand | SCPT | 1 | Chow |
| 15 | EURIPIDES 1, Eemshaven, Netherlands | 30 m of loose to firm silty sands, silts, and clays over very dense sands | SCPTu | 1 | Baaijens and Kolk |
| 16 | EURIPIDES 2, Eemshaven, Netherlands | Approximately 30 m of loose to medium silty sands, silts, and clays over very dense sands | SCPTu | 1 | Baaijens and Kolk |
| 17 | Factory building site, Jiangsu Province, China | Marine silty clay | SCPTu | 1 | Miao et al. |
| 19 | Flanders clay site, Merville, France | Silt over stiff homogeneous clay | CPTu + DHT | 2 | Ali |
| 20 | Foothill Medical Center (FMC), Calgary, AB, Canada | Sandy clayey silt over hard silty clay till | SCPTu | 1 | Kort |
| 21 | Georgia Tech Campus, Sixth Street (west), Atlanta, GA, USA | Piedmont residual silty sand | CPT | 2 | Mayne and Harris |
| 22 | Gilmerton Bridge, Pier 12, Chesapeake, VA, USA | Silty sand and clay over Yorktown marl (calcareous sediments) | SCPTu | 1 | Pang et al. |
| 23 | Golden Ears Bridge (GEB) site: (N. Bank), Maple Ridge, BC, Canada | Thick deposits of soft to firm silty clays | SCPTu | 1 | Amini et al. |
| 24 | Golden Ears Bridge (GEB) site: (S. Bank), Langley, BC, Canada | Silty sands and silts over dense sand with soft to firm silty clay below 40 m | SCPTu | 1 | Amini et al. |
| 25 | Golden Ears Bridge (GEB) site: (S. Bank), Langley, BC, Canada | Gravelly sand over soft to firm thick silty clays below 6 m | SCPTu | 1 | Amini et al. |
| 26 | Grimsby Research Site, Waltham, UK | Very stiff gravelly clay till | SCPTu | 1 | Brown |
| 27 | Guanabara Bay, Rio-de-Janeiro, Brazil | Very soft clay | SCPTu | 1 | Alves et al. |
| 29 | High Prairie Health Complex, Northern Alberta, Canada | Soft to stiff silty clay | CPTu + SDMT | 2 | Padros and Papanicola |
| 30 | Holmen sand, Drammen, Norway | Loose medium to coarse sand | SCPTu | 1 | Gregersen et al. |
| 32 | Interstate Highway I-85 Bridge, Newnan, Coweta County, GA, USA | Silty sand to sandy silt overlying partially weathered Gneissic Granite rock | SCPTu | 1 | Mayne and Schneider |
| 33 | Jackson County Electrical Power Facility, Center, GA, USA | Silty sand to sandy silt of Piedmont residuum over partially weathered schist | SCPTu | 1 | Mayne and Elhakim |
| 34 | Kinnegar site near Belfast Lough in Northern Ireland | Soft organic clayey silt (“sleech”) | SCPTu | 2 | McCabe & Lehane |
| 38 | Limelette test site, Brussels, Belgium | Silty/sandy clay over clayey sand | SCPT + CPT | 5 | Alboom & Whenham |
| 39 | LNG storage site, Delaware River, Gloucester county, NJ, USA | Varved clayey silt over dense gravelly sand over dense residual clayey sand | SCPTu | 1 | Tan and Lin |
| 40 | Lock and Dam 26 Project, Mississippi River, IL, USA | Glacial gravelly sand | CPTu | 1 | Tucker and Briaud |
| 41 | Lulu Island, University of British Columbia Pile Research Site (UBC PRS), BC, Canada | Soft silty clay over medium dense sand over clayey silty sand | SCPTu | 2 | Davies |
| 42 | Ministry of Transportation & Highways Pile Research Site (MOTH PRS), Alex Fraser Bridge, BC, Canada | Soft silty clay over medium dense sand over clayey silty sand | SCPTu | 1 | Davies |
| 43 | New Museums, Gault clay, Central Cambridge, UK | 0.5 m of shallow gravelly fill over stiff fissured clay | SCPTu | 1 | Butcher and Lord |
| 44 | Northwestern University NGES, Evanston, IL, USA | 8-m sand fill over soft-medium clay | SCPTu | 3 | Finno |
| 45 | Noetsu Bridges No. 3 and 4, Noto Peninsula, Japan | Diatomaceous mudstone | SCPTu | 1 | Matsumoto et al. |
| 46 | Old San Juan site, Puerto Rico | Interbedded sand and clay | SCPTu | 1 | Pando et al. |
| 48 | Pentre silt, Shropshire, UK | Very silty clay to silt | SCPTu | 1 | Chow |
| 49 | Pinner’s Point Interchange, Portsmouth, VA, USA | Interbedded sand and clay soils of Norfolk Formation overlying medium to dense sand of Yorktown Formation | SCPTu | 2 | Kort et al. |
| 50A | Pitt River Bridge, Vancouver South, BC, Canada | Interbedded silt, clay, and sand over thick layer of silty clay | SCPTu | 1 | Tara |
| 51 | Refinery Expansion Project, Mid-west, USA | Sand deposit over compressible post-glacial lacustrine clay/silty clay till over limestone bedrock | CPTu | 2 | Fellenius and Ochoa |
| 53 | Sandpoint, along the shores of Lake Pend Oreille, Northern Idaho, USA | Silty clayey sand over soft silty clay | SCPTu | 1 | Fellenius et al. |
| 54 | San Francisco Bay Mud, I-280 Caltrans Load Tests, CA, USA | Uniform soft silty clay over clayey to sandy silt | SCPTu | 3 | Brittsan and Speer |
| 56 | Shirasu soil, lanima, Southern Kyushu, Japan | Clean sand over silty sand over silty clay | CPTu | 2 | Takesue et al. |
| 57 | South Temple test site on I 15, Salt Lake City, Utah, USA | Silty sands and sandy clays over sensitive clay below 5 m | SCPTu | 1 | Garner |
| 58 | Spring Villa, Opelika NGES, AL, USA | Residual fine sandy silt to silty fine sands of the Piedmont geology | SCPTu | 11 | Brown |
| 59B | State Road 49, Jasper County, Indiana, USA | Silt dominated multilayered soil | CPTu + SPT N | 1 | Seo et al. |
| 60 | Texas A&M University NGES clay site, College Station, TX, USA | Very stiff clay and stiff to hard sandy clays | SCPTu | 1 | Briaud et al. |
| 61 | Texas A&M University NGES sand site, College Station, TX, USA | Medium dense sand to silty and clayey sand over stiff clay | SCPTu | 1 | Briaud et al. |
| 62 | Trunk Hwy 212 Bridge No. 10038 near Minneapolis, MN, USA | Stiff clay loam glacial till over dense sand | SCPTu | 1 | Reuter |
| 63 | Trunk Hwy 52 Lafayette Bridge over the Mississippi River, St. Paul, MN, USA | Fine to coarse gravelly sands with clay layers | SCPTu | 1 | Komurka and Grauvogl Graham |
| 65 | University of Massachusetts Amherst NGES, Amherst, MA, USA | Desiccated crust over soft varved silty clay | SCPTu | 2 | Iskander et al. |
| 66 | University of Porto, Portugal (FEUP), ISC-2 experimental site | Residual silty sand | CPTu + DHT | 2 | Viana da Fonseca et al. |
| 67 | University of Texas NGES, Houston, TX, USA (NGES UH) | Stiff Beaumont clay over sandy clay | SCPTu | 1 | Ata and O'Neill |
| 69 | W. R. Bennett Bridge, Okanagan Lake at Kelowna, BC, Canada | Loose to medium dense lacustrine silts and sandy silt overlying sand | CPTu | 1 | Naesgaard et al. |
| 70 | Wakota River Bridge site (I 494 Mississippi River Bridge), MN, USA | Sand with intermittent layers of silt and clay | SCPTu | 2 | Dasenbrock |

## 5. SELF 场地（Excel 原始数据，3 根桩）

| 工作簿场地 | 桩 | 位置 | 土层（自 excel_site_layers.csv） | 桩长 |
|---|---|---|---|---|
| NO.40 | SPB | São Paulo, Brazil | silty sand (0.0–25.0 m) | 8.7 m |
| NO.67 | USPB1 | São Paulo, Brazil | clay and silt (0.0–7.0 m) / silty sand (7.0–20.0 m) | 9.4 m |
| NO.68 | USPB2 | São Paulo, Brazil | clay and silt (0.0–7.0 m) / silty sand (7.0–20.0 m) | 9.4 m |

## 6. 数据质量与使用注意事项

1. **数字化精度**：由 418 页 PDF 附录 E 的光栅插图经颜色掩膜 + 坐标轴自动标定提取。与 Excel 原始 CPT 交叉验证（Site 1 Thailand）：相关系数 r≈0.93，中位偏差 0.138 MPa；深度轴标定残差中位 ≈0.03 m。深度范围 0–140 m、采样间距 0.1–0.2 m。
2. **已核验的场地特性（非错误）**：
   - 若干场地曲线并非从 0 m 开始（TOP_OFF），为原图真实数据起点；
   - Site 36 原文注明 "qt readings not reported"，该场地无 Qb 桩，未纳入本数据集；
   - 部分 u₂ 轴含负值段（孔压消散），已保留符号。
3. **Vs 可用性**：仅 SCPTu 场地有 Vs 列，其余为空；Site 59 的 Vs 为经验相关估算（非实测）。
4. **u₂ 可用性**：SELF 3 份 Excel CPT 的 u₂ 列为空。
5. **tip 插值**：桩端值在桩长 L 处线性插值；若 L 超出 CPT 深度范围则取端点值（本数据集中无此情形）。
6. **Qb 拆分口径**：实测桩优先取文献实测端阻；仅有 Qm、Qs 时按 Qb = Qm − Qs 反算；方法均值为多解释方法结果的算术平均，均包含在 Qb_source 中区分。
7. **场地号对应**：PDF 场地 50A↔PRB '73、50B↔PRB '07、59A↔SR49 P1（无 Qb，未收录）、59B↔SR49 P2，依据论文版式顺序与桩型交叉确认。
