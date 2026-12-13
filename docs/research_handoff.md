# 下一阶段研究基点

当前自主方案线上最高分为 [rest_salary_calendar_no25](cahe_learning.md) 的 **161.1203**，其比较基线为 CAHE-CP-Huber 的 158.6410，冻结研究基线为 CAHE 的 **157.1242**。台账用 `best_online_submission_id` 记录最高分，用历史字段 `champion_submission_id` 定位冻结基线。成绩均为用户报告的实测值。[成绩台账](../results/submissions/online_submissions.json) · [历史正负结果索引](research_closeout.md)

## 数据和权重

| 环境 | 数据与入口 |
| --- | --- |
| 本地 Windows 主 checkout | `D:/专业学习资料/机器学习/实践项目/project/Purchase Redemption Data/` 下放有用户流水、用户资料、收益率、Shibor 和提交样例。用 `python -m src.data.pipeline --raw-dir "<原始数据目录>" --processed-dir data/processed --output-dir data/cache/data_audit` 生成分层 Parquet。现有聚合数据位于主 checkout 的 `data/processed/`。 |
| 云端 Git checkout | `results/eda/daily_activity.csv` 提供全体用户日级实际量与聚合特征，金额单位为分。CP 系列入口为 `experiments.chuanyu_reconstructed.load_daily_series_from_eda`。原始用户流水、私有历史代码和权重只在本机。 |
| 历史归档 | `results/metrics/stage7/daily_backtest.csv` 保存 TNE 对照，`results/metrics/chuanyu_generalization/daily_backtest.csv` 保存 WHC 后的 Mech1，`results/metrics/deep_closeout/{daily,ensemble_daily}.csv` 保存逐 seed 及融合预测。按起报日或 fold、目标日及目标列对齐，显式检查缺日与重复。 |
| 本地 GPU | 主 checkout 的 `checkpoints/final_deep/` 有 288 份权重，`checkpoints/deep_closeout/` 有 768 份。后者 ZIP 为 `checkpoints/deep_closeout-768.zip`，SHA256 为 `63e16f40a51ae7fee104c191147b4744e2d9b5f633a2f9bf4f7e97ef4e605f88`。用 `experiments.final_deep_replay` 和 `experiments.deep_closeout_replay`，显式传入本机 `--daily` 与 `--weights` 路径。Git 保留权重清单、训练曲线和逐 seed 结果。 |

## 模型、窗口与复现

普通日申购为 90% 线性底座、5% CP-iTransformer、5% CP-MLP。保护日只用线性底座。CAHE 用 CP-OLS，CAHE-CP-Huber 用相同 24 列设计和自由截距的 CP-Huber。赎回共享 TNE + WHC，9 月提交按原文本逐字段核验。CP 特征从 2014-03-31 构造，拟合从 2014-04-01 开始。部署截止日为 2014-08-31，预测 9 月 1–30 日。[模型架构](cahe_final_report.md)

```shell
python -m experiments.verify_cahe
python -m experiments.cahe_purchase_huber --out data/cache/cahe_huber_backtest
python -m experiments.verify_cahe_purchase_huber --output data/cache/cahe_huber_september
```

原 CAHE 命令从冻结归档逐字节复现。Huber 回测重新拟合 5–8 月四个自然月，截止日依次为 04-30、05-31、06-30、07-31。9 月核验重新拟合 CP-Huber，混入归档五 seed 神经预测，核对申购金额、全文件 SHA256 和赎回字段。指定输出时导出已核对的实提原字节。神经网络和 TNE 的重训属于各自的上游实验。

标准 11 折由 `experiments.stage4.fold_windows()` 提供，四个自然月和七个重叠周窗分别汇总。评分入口为 `cliff_points()` 和 `summarize_fold()`，辅以 WAPE 和金额偏差。离线代理分与天池成绩分别报告。新候选需声明信息可得时点、成熟验证标签与比较口径。[评估协议](evaluation_protocol.md)

## 独立研究入口

- 外部方案复现可查[开源参考基线](reference_experiments.md)、[CP-OLS 复现](chuanyu_reconstructed_experiments.md)和[特征迁移](chuanyu_model_transfer.md)。记录来源与未公开步骤，固定日期后对齐同窗归档。
- 历史证据对照可从[研究索引](research_closeout.md)、[渠道残差](channel_turnover_holdouts.md)与[最终深度学习实验](deep_closeout.md)入手。已有弱模型融合、事件残差、分群、神经消融和赎回退化的负结果。各工作使用独立分支与输出目录。

5、6 月神经对照是根据开发数据筛定配置后的回顾性回放。7、8 月缺第 31 日同起点神经预测，完整自然月只比较申购组件。8 月数据此前已被查看，9 月无逐日线上真值，单次线上提升无法确认跨月稳定性。
