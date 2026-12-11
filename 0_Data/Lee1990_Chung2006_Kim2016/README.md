# Lee 1990 / Chung 2006 / Kim 2016 — 离心机 CPT/贯入实测剖面

来源：`0_Data/otherdata/2026_CEM_CPT_Pile/`（CEM-CPT-Pile 投稿配套数字化数据），
由 `.mat` 导出为本目录 CSV（2026-10-25）。**全部为从论文图件数字化的实测数据，未经
原始资料核对，使用前须回原文核对并确认引用许可。**

| 文件 | 试验 | 内容 | 列 |
|---|---|---|---|
| `lee1990_t1..t4.csv` | Lee (1990, Cambridge PhD)，Ticino 砂离心机 CPT，锥 B=10 mm，四档加速度 Ng=10/20/40/80 | qc 剖面 | `z_over_B`（归一化深度 z/B，无量纲）, `qc_MPa` |
| `chung2006_cone.csv` / `chung2006_plate.csv` | Chung (2006)，Burswood 黏土离心机（Ng=100，锥原型直径 ≈1.12 m，对应模型 11.2 mm） | cone / plate 两种贯入器端阻 | `depth_m`（原型深度 m）, `q_MPa` |
| `kim2016_s1..s3.csv` | Kim et al. (2016)，硅砂离心机微型锥 B=10 mm，试验 T2-3（Dr=82%）：**S1=30g、S2=50g、S3=70g**（2026-11-19 回原文核实，原文 Table：T2-3 行） | qc 剖面 | `z_over_B`, `qc_MPa` |

注意：

- Kim 2016 的 `.mat` 中 qc 为 100 点行向量、不带深度，深度坐标取自配套计算文件
  `T2_3_S1.mat` 的 `zz_B`（0–30，同为 100 点）。**该对应关系经用户确认无需回原文
  核对（2026-11-19），按现状使用**。
- 完整引文（2026-11-19 核自原文 PDF，存 `0_Data/otherdata/2026_CEM_CPT_Pile/Validation_Kim2016/`）：
  Kim, J. H., Choo, Y. W., Kim, D. J., & Kim, D. S. (2016). Miniature cone tip resistance
  on sand in a centrifuge. *Journal of Geotechnical and Geoenvironmental Engineering*,
  142 卷. DOI: 10.1061/(ASCE)GT.1943-5606.0001425。
- Chung 2006 的锥原型直径 1.12 m 取自 CEM-CPT-Pile 脚本（`B_Probe=1.12, Ng=100`）。
- 本组数据**无桩端阻力**，不能用于 qp 预测验证；仅用于检验核在锥尺度 d_c 上的
  平滑 / 过渡行为，以及 φ′→χ 反演链（砂组）。
