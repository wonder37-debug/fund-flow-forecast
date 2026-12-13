# 研究成果索引与课程报告材料

**当前自主方案最高分为 [rest_salary_calendar_no25](cahe_learning.md)，天池实测 161.1203 分。** CAHE（157.1242）为冻结研究基线。[最终报告](cahe_final_report.md) · [成绩台账](../results/submissions/online_submissions.json) · [最高分 CSV](../results/submissions/cahe_online_followup/rest_salary_calendar_no25.csv) · [研究交接](research_handoff.md)

## 正式名称与历史标识

| 正式名称 | 英文全称或含义 | 历史名称或标识 |
| --- | --- | --- |
| CP Features | Calendar and Periodicity Features | Chuanyu 特征 |
| CP-OLS | Calendar and Periodicity-enhanced OLS | Chuanyu OLS |
| CP-Ridge、CP-LightGBM 等 | 使用 CP Features 的对应模型 | Chuanyu Ridge、Chuanyu LightGBM 等 |
| CP-iTransformer | 使用 CP Features 的 iTransformer | 最终深度学习实验的 `inverted_separate`（申购）、`inverted_long`（赎回） |
| CP-MLP | 使用 CP Features 的 MLP | `mlp_long`（申购）、`mlp_wide`（赎回） |
| TNE | Tree–Neural Ensemble | Stage 5.2 Hybrid 赎回列，即原 四模型融合 赎回集成 |
| WHC | Weekday Holiday Calibration | Mech1 的赎回局部校准 |
| CAHE-Base | CP-OLS + 经 WHC 校准的 TNE | Mech1，`mech1_chP_s52R_weekdayHolidayCal`，156.8797 |
| CAHE | Calendar-Aware Heterogeneous Ensemble，冻结研究基线 | `final_mech1_neural_pair_P10`，157.1242 |
| CAHE-CP-Huber | 申购线性分支采用固定尺度 Huber | `cahe_purchase_huber_201409`，158.6410 |

历史报告中的 `Surg` 系列是局部手术式修正的候选标识。它们保留原名、证据和结论。[历史机制审计](chuanyu_generalization_research.md)

## 成果导航

| 研究线 | 保留的证据与结论 |
| --- | --- |
| 数据与统计基线 | 日历、EDA、数据审计、自然月/滚动窗评估；Stage 2 工作日与统计组合、异常和月度偏差。[数据入口](stage1_summary.md) · [Stage 2](stage2_summary.md) |
| 树模型与原竞赛复现 | lag、滚动特征、日历、分路线训练与调休消融。Stage 3 实测 112.435；四模型融合/V2 为 140.6838/133.7200，Stage 4 leaf12 为 136.9298。[Stage 3](stage3_summary.md) · [调休](stage3_makeup.md) · [四模型与五模型融合](stage3.5_experiments.md) · [Stage 4](stage4_experiments.md) |
| 评分与分目标组合 | 成熟残差校准、混合权重及损失敏感性。Stage 5.1 为 140.9074，Stage 5.2 的申购与 四模型融合 赎回组合为 141.0157；学习权重与强校准未持续领先。[Stage 5.1](stage51_experiments.md) · [Stage 5.2](stage52_experiments.md) · [Hard-Cliff 解码](hard_cliff_bayes_experiments.md) |
| 余额与分群 | ReferenceBaseline 余额缩放版实测 110.0305。保留复现近似、修复消融、账本加总、CI/PRReg 和阶段 6 神经网络的成功与反例。[开源参考基线](reference_experiments.md) · [修复](reference_repair.md) · [账本](ledger_bottom_up_experiments.md) · [CI/PRReg](ci_prreg_experiments.md) · [神经网络交接](deep_learning_handoff.md) |
| 跨窗与局部干预 | 追加偏移窗、星期匹配、用户复购、余额存量、分布漂移与模型组合。TimesFM 共识 132.3999、长周末局部修正 134.0828，Stage 7.1 混合 140.8667。[Stage 7](stage7_research.md) · [扩展](stage7_extension.md) · [再评估](stage7_reassessment.md) · [组合](stage7_ensemble_experiments.md) · [局部修正](stage71_local_correction_experiments.md) |
| 用户级流水 | Tweedie、微观—宏观聚合、资金持有时间与右删失处理；区分可观测持有行为、假设与预测增益。[Stage 8](stage8_user_level_experiments.md) · [8.1](stage81_micro_macro_experiments.md) · [持有时间](stage8_funding_research.md) |
| CP-OLS 复现与特征迁移 | CP-OLS 143.5028、优化版 120.4943、CP-OLS 申购与 TNE 赎回拼接 154.1104。比较原始、clean、Stage 3 和组合特征，覆盖 OLS、SVR、CatBoost、LightGBM、XGBoost 和 TabPFN。Ctrl1 149.6935、Ctrl2 150.2156、LightGBM 申购 148.4489 均低于当时最高分方案。[复现](chuanyu_reconstructed_experiments.md) · [拼接与优化](chuanyu_optimization_experiments.md) · [模型迁移](chuanyu_model_transfer.md) |
| 日历、反转与阶段终点 | 早期资金阶段、周期率/交互消融、日形状与总量归因。WHC 单日修正提升 2.7693；Mech3 实测 151.7936。#27 月末渠道残差改善 5/11 个转入、4/11 个转出事件，四个最高分方案月份平均综合代理分均下降。[特殊日期](chuanyu_calendar_residuals.md) · [Mech 系列](chuanyu_generalization_research.md) · [反转](online_reversal_audit.md) · [月末最终结果](channel_turnover_holdouts.md) |
| CUDA 训练与集成 | CP-iTransformer、CP-MLP 结构、特征、超参数、收敛与五种子复核，保留全部配置、逐日预测及未达标组合。[首轮实验](final_deep.md) · [最终深度学习实验](deep_closeout.md) · [曲线与代理分图](../results/metrics/deep_closeout/curves_and_transfer.png) |
| 申购稳健拟合 | 四个自然月、离线 NO-GO 和 9 月实测 158.6410。[实验报告](cahe_purchase_huber.md) |
| 课程报告与最终发布 | CAHE 完整架构、TNE、WHC、三份线上成绩、结果局限和无训练复现。[报告正文](cahe_final_report.md) |

## 目录与复现

`src/data`、`src/features`、`src/models` 分别存放数据处理、特征与模型；`experiments` 是可运行的实验入口；`configs` 保存冻结参数及验证协议；`results/metrics` 保存逐日、逐折和消融文件；`results/submissions` 保存提交物和台账。各报告保留实验当时的选择，最新状态以台账为准。

项目最终配置、权重位置及无训练复现见[最终报告](cahe_final_report.md#无训练复现与归档)。传统模型、GPU 实验及用户级研究各自保留代码、原始实验标识、图表与正负结果。冻结的离线晋级判断保留在各轮 `decision.json`，最终发布依据天池测评成绩。