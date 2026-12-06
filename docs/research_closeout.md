# 传统机器学习与业务机制阶段归档

**冻结发布为 Mech1，实测 156.8797。** 申购沿用原始 Chuanyu OLS，赎回继承 Stage 5.2 Hybrid。以 154.1104 文件为父版本，使用截至 2014-08-31 的历史假期赎回与此前 28 天均值的比值中位数，对未来落在工作日的假期进行 75% 校准。9 月只有 8 日赎回从 230691098 分变为 166407385.3647713 分，其他 59 格数值一致。两份实测文件均保留原始字节。[发布文件](../results/submissions/chuanyu_generalization/mech1_chP_s52R_weekdayHolidayCal.csv) · [父版本](../results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv)

- Mech1 SHA256 为 `b904b981e9f361fd7fd18d9d131c3bf8342dfbacfc0ee99fa345957546f4929f`。
- 父版本 SHA256 为 `a43338189dacd3bba11b4a128c108863fb745e8718a3529d7127144adcac90b0`。
- 本阶段末台账有 43 条提交文件记录，其中 29 条有实测分。另列 Gen1 145.7987、Mech2 154.5629 两条未提交的理论组合；无可核验 CSV 的历史报告成绩单列。部分旧文件只在本地归档，台账保留其位置与指纹。[完整台账](../results/submissions/online_submissions.json)

## 成果导航

| 研究线 | 保留的证据与结论 |
| --- | --- |
| 数据与统计基线 | 日历、EDA、数据审计、自然月/滚动窗评估；Stage 2 工作日与统计组合、异常和月度偏差。[数据入口](stage1_summary.md) · [Stage 2](stage2_summary.md) |
| 树模型与原竞赛复现 | lag、滚动特征、日历、分路线训练与调休消融。Stage 3 实测 112.435；Gemini V1/V2 为 140.6838/133.7200，Stage 4 leaf12 为 136.9298。[Stage 3](stage3_summary.md) · [调休](stage3_makeup.md) · [V1/V2](stage3.5_experiments.md) · [Stage 4](stage4_experiments.md) |
| 评分与分目标组合 | 成熟残差校准、混合权重及损失敏感性。Stage 5.1 为 140.9074，Stage 5.2 的申购与 V1 赎回组合为 141.0157；学习权重与强校准未持续领先。[Stage 5.1](stage51_experiments.md) · [Stage 5.2](stage52_experiments.md) · [Hard-Cliff 解码](hard_cliff_bayes_experiments.md) |
| 余额与分群 | ChampionBaseline 余额缩放版实测 110.0305。保留复现近似、修复消融、账本加总、CI/PRReg 和阶段 6 神经网络的成功与反例。[Champion](champion_experiments.md) · [修复](champion_repair.md) · [账本](ledger_bottom_up_experiments.md) · [CI/PRReg](ci_prreg_experiments.md) · [神经网络交接](deep_learning_handoff.md) |
| 跨窗与局部干预 | 追加偏移窗、星期匹配、用户复购、余额存量、分布漂移与模型组合。TimesFM 共识 132.3999、长周末局部修正 134.0828，Stage 7.1 混合 140.8667。[Stage 7](stage7_research.md) · [扩展](stage7_extension.md) · [再评估](stage7_reassessment.md) · [组合](stage7_ensemble_experiments.md) · [局部修正](stage71_local_correction_experiments.md) |
| 用户级流水 | Tweedie、微观—宏观聚合、资金持有时间与右删失处理；区分可观测持有行为、假设与预测增益。[Stage 8](stage8_user_level_experiments.md) · [8.1](stage81_micro_macro_experiments.md) · [持有时间](stage8_funding_research.md) |
| Chuanyu 复现与迁移 | 原 OLS 143.5028、优化版 120.4943、申购与 Stage 5.2 赎回拼接 154.1104。比较原始、clean、Stage 3 和组合特征，覆盖 OLS、SVR、CatBoost、LightGBM、XGBoost 和 TabPFN。Ctrl1 149.6935、Ctrl2 150.2156、LightGBM 申购 148.4489 均低于当时冠军。[复现](chuanyu_reconstructed_experiments.md) · [拼接与优化](chuanyu_optimization_experiments.md) · [模型迁移](chuanyu_model_transfer.md) |
| 日历、反转与阶段终点 | 早期资金阶段、周期率/交互消融、日形状与总量归因。Mech1 单日修正提升 2.7693；Mech3 实测 151.7936。#27 月末渠道残差改善 5/11 个转入、4/11 个转出事件，四个冠军月份平均综合代理分均下降。[特殊日期](chuanyu_calendar_residuals.md) · [Mech 系列](chuanyu_generalization_research.md) · [反转](online_reversal_audit.md) · [月末最终结果](channel_turnover_holdouts.md) |

## 目录与复现

`src/data`、`src/features`、`src/models` 分别存放数据处理、特征与模型；`experiments` 是可运行的实验入口；`configs` 保存冻结参数及验证协议；`results/metrics` 保存逐日、逐折和消融文件；`results/submissions` 保存提交物和台账。各报告保留实验当时的选择，最新状态以台账为准。

使用 README 的 CPU 环境，从仓库根目录运行。已有聚合数据时可直接从第二条开始。冠军核验以已评分父文件为输入，在内存中重建全部 30 行并逐字节比较；无需历史神经网络权重。#27 的原始数据依赖和固定输入 SHA256 见[实验配置](../configs/channel_turnover_holdouts.json)。

```powershell
.venv/Scripts/python -m src.data.pipeline --raw-dir 'Purchase Redemption Data' --processed-dir data/processed --output-dir results/audit
.venv/Scripts/python -m experiments.verify_mech1
$env:MPLBACKEND='Agg'
.venv/Scripts/python -m pytest -q -rs
```

本阶段停止扩展模型及融合权重。历史研究支持保留逐日时点、分目标建模和金额核账；尚未找到能可靠预判下一次线上胜负的代理筛选规则。后续专项的训练起点、GPU 环境与失败对照见[深度学习交接](deep_learning_handoff.md)。
