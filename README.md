# CAHE Ensemble

CAHE Ensemble 用七个模型预测 2014 年 9 月 1–30 日的每日申购与赎回总额。最终课程提交的天池实测成绩为 **167.1820 分**。

[最终提交 CSV](results/submissions/cahe_ensemble/cahe_ensemble_201409.csv) · [模型与复现说明](docs/cahe_ensemble.md) · [训练配置](results/metrics/cahe_ensemble/training/run.json) · [回测与消融](results/metrics/cahe_ensemble/summary.csv)

## 运行

在 Python 3.13.5 环境中，将比赛原始文件 `user_balance_table.csv`、`mfd_day_share_interest.csv` 和 `mfd_bank_shibor.csv` 放入 `Purchase Redemption Data`。在仓库根目录执行以下命令，使用新的输出目录。

```bash
python -m pip install -r requirements-cahe-ensemble.txt
python -m experiments.cahe_ensemble --raw "Purchase Redemption Data" --out run_cahe
python -m experiments.verify_cahe_ensemble --check-run run_cahe
```

生成程序从原始数据逐月训练，输出 `run_cahe/cahe_ensemble_201409.csv`。验证程序单独运行。文件无表头，列序为 `YYYYMMDD,申购,赎回`，金额以分计。

## 模型

|阶段|方法|
|---|---|
|申购|CP Features 与工作日发薪特征用于 CP-Huber。普通日按 90% CP-Huber、5% CP-iTransformer、5% CP-MLP 融合，节假日、调休上班日及假期前后三天只用 CP-Huber。|
|赎回|TNE 等权融合 CatBoost、LightGBM、NLinear 和 MiniSOFTS。WHC 根据历史假日水平校准工作日型假日。|
|赎回校准|峰值日期预测结合历史标注与预测残差。两路日期一致时，峰值倍率集成等权合并两种估计。日历赎回校准处理假期末日和周日补班，跳过已调整的峰值日。|

[逐日回测](results/metrics/cahe_ensemble/daily.csv) · [时间边界审计](results/metrics/cahe_ensemble/audit.json) · [训练日志](results/metrics/cahe_ensemble/training/training.jsonl)

<details>
<summary>早期研究、历史提交及其运行方法</summary>

机器学习课程实践项目。以阿里天池竞赛历史交易为基础，预测 2014 年 9 月全体用户每日申购和赎回总额，金额统一使用分。阶段一建立数据、EDA 和基线，阶段二完成统计模型比较并生成两份 9 月预测。

项目已归档早期线上成绩与研究基点。[CAHE 最终报告与架构图](docs/cahe_final_report.md)记录当时的模型、提交原件与无训练复现。[研究成果索引](docs/research_closeout.md)汇总课程报告材料、正式命名、实验图表和历史正负结果。[研究交接](docs/research_handoff.md)列出数据、权重和同窗评估入口。

独立的 [ReferenceBaseline 实验报告](docs/reference_experiments.md) 汇总了开源参考方案的数据处理、11 折历史回测、与 Stage 5.2 的同窗对照及两份 9 月预测。天池测评记录显示原统一余额版得分 110.0305；后续[修复实验](docs/reference_repair.md)核对了国庆前残差迁移、补班、月度水平和分目标余额修正。

## 历史线上评测

**CAHE-CP-Huber 实测 158.6410 分。** 它只替换 CAHE 的申购线性底座，提升 1.5168 分。[实提 CSV](results/submissions/cahe_purchase_huber/cahe_cp_huber_201409_NO-GO.csv) · [实验报告](docs/cahe_purchase_huber.md)

**冻结研究基线 CAHE 实测 157.1242 分**，高于 CAHE-Base 的 156.8797 分。普通日的申购由 CP-OLS、CP-iTransformer、CP-MLP 以 90% / 5% / 5% 融合，保护日保留 CP-OLS。赎回采用 TNE 等权集成并应用 WHC 工作日型节假日校准。[冻结基线 CSV](results/submissions/deep_closeout/final_mech1_neural_pair_P10.csv) · [架构图与规则](docs/cahe_final_report.md#cahe-架构)

| 历史提交方案 | 天池测评成绩 |
| --- | ---: |
| CP-iTransformer，双目标五种子均值 | 119.6580 |
| CP-iTransformer + CP-MLP，双目标五种子等权融合 | 116.8634 |
| CAHE（冻结基线） | 157.1242 |
| **CAHE-CP-Huber** | **158.6410** |

成绩为用户报告的天池实测。原 CAHE 可从归档预测逐字节复现。CP-Huber 在复算申购并核验赎回后可导出实提原件。[成绩台账](results/submissions/online_submissions.json)

```powershell
python -m experiments.verify_cahe --output data/cache/cahe_reproduced
python -m experiments.cahe_purchase_huber --out data/cache/cahe_huber_backtest
python -m experiments.verify_cahe_purchase_huber --output data/cache/cahe_huber_september
```

CP Features 与 CP-OLS 借鉴 ChuanyuXue 的公开方案。项目后续工作包括因果周期率、深度残差模型、五种子复核、WHC 与 CAHE 的日期感知融合。[开源方案](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline) · [项目复现与技术来源](docs/cahe_final_report.md)

## 环境与数据

实验环境为 Windows 和 Python 3.13。以下 PowerShell 命令在项目根目录执行。

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

也可以用 `python -m venv .venv` 创建环境，再用 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` 安装。

运行全量 `pytest` 时使用 CI 同款依赖。阶段 3.5 及后续融合模型实验另需 `requirements-stage35.txt` 和本地原始归档。

```powershell
$python = '.\.venv\Scripts\python.exe'
uv pip install --python $python -r requirements-stage3.txt
& $python -X utf8 -m pytest -q
```

使用 pip 时，安装命令替换为 `& $python -m pip install -r requirements-stage3.txt`。

将原始数据放在项目根目录下的 `Purchase Redemption Data/`，保留以下文件名。

| 文件 | 内容 |
| --- | --- |
| `user_balance_table.csv` | 用户每日余额及交易记录 |
| `user_profile_table.csv` | 用户资料 |
| `mfd_day_share_interest.csv` | 基金日收益率 |
| `mfd_bank_shibor.csv` | 银行间同业拆放利率 |
| `comp_predict_table.csv` | 无表头的 3 行提交格式示例 |

原始 CSV、Parquet 缓存、课程指导书和报告模板保存在本地。目录 `results/` 包含汇总数据、实验指标、图表和预测文件。[天池数据集入口](https://tianchi.aliyun.com/dataset/13319)

## 复现实验

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m src.data.pipeline
& $python -m src.features.calendar
& $python -m src.eda
& $python -m experiments.baselines
```

数据流水线先在 `data/processed/` 生成 L1 用户明细、L2 群体日序列和 L3 全体用户日序列。EDA 读取本地数据，回测模型只接收训练截止日及以前的日级目标与未来已知日期。默认在 2014 年 4—7 月选型、8 月固定评估，随后生成 30 天的 9 月基线预测。加权 MAPE 与 11 折硬悬崖评分均属于**离线代理指标**，与天池评分口径不同。

| 路径 | 内容 |
| --- | --- |
| `src/data/` | 原始数据校验、分层汇总与数据审计 |
| `src/features/`、`configs/` | 历史日历与因果时间特征 |
| `src/eda.py` | 实际数据探索和绘图 |
| `src/models/`、`src/evaluation.py` | 模型接口与时序回测 |
| `src/submission.py`、`experiments/` | 提交文件校验与可追踪实验入口 |
| `tests/`、`results/` | 正确性测试与可复现产出 |

## 阶段二预测

默认使用审查后发布的冻结记录和 8 月评估证据。程序先与 `configs/stage2_release.json` 中钉住的指纹比对，再拟合截至 2014-08-31 的历史。复用仓库中的冻结记录时，使用 Python 3.13.5 和 `requirements.txt` 中的依赖版本。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m experiments.stage2_forecast --output-dir data/cache/stage2-repro/september
```

[阶段二主预测](results/submissions/stage2/stage2_primary.csv) · [备选预测](results/submissions/stage2/stage2_backup.csv) · [特殊日期预测对照](results/submissions/stage2/calendar_comparison.csv)

## 阶段三预测

阶段三使用 `requirements-stage3.txt` 叠加固定版本的 scikit-learn 和 LightGBM。默认导出校验版本管理中固定的冻结记录和 8 月证据，再使用截至 2014-08-31 的 427 天历史生成预测。沿用 Windows、Python 3.13.5 可以复现发布文件。

```powershell
$python = '.\.venv\Scripts\python.exe'
uv pip install --python $python -r requirements-stage3.txt
& $python -m experiments.stage3_release forecast --output data/cache/stage3-repro/september
```

[阶段三主预测](results/submissions/stage3/stage3_primary.csv) · [备选预测](results/submissions/stage3/stage3_backup.csv) · [特殊日期对照](results/submissions/stage3/calendar_comparison.csv)

## 阶段 3.5 预测

阶段 3.5 复现四模型融合和五模型融合，并在同一前向评估协议下比较赎回水平、双周期、渠道分解与模型融合。两份 9 月预测按 B、A 顺序供天池评测。 [候选 B](results/submissions/stage3.5/phase3_backup_tree50.csv) · [候选 A](results/submissions/stage3.5/phase3_backup_v1_shape.csv) · [研究结果](docs/stage3.5_summary.md)

## Stage 7 预测研究

Stage 7 开始时，Stage 5.2 Hybrid 的最高得分为 **141.0157**。TimesFM 与 Chronos-2 的赎回方案在 27 个历史窗口赢了 25 个，线上得 **132.3999**。续研核对了评分、9 月渠道变化与账户流水，实际检验了账户预测、余额约束、定期交易和节前节后资金转移。长周末候选仅调整 9 月 5、8、9 日的申购和赎回，实测 **134.0828**，低于 Hybrid **6.9329** 分。[续研报告与提交依据](docs/stage7_reassessment.md) · [已评分长周末 CSV](results/submissions/stage7/long_weekend_settlement.csv) · [上一轮扩展](docs/stage7_extension.md) · [首轮研究](docs/stage7_research.md)

## Stage 8 资金来源与持有时间研究

本轮 Stage 8 续研检验了提前公布的 IPO 日程、入金后的首次转出及全账户余额的持有时间结构。普通日 LIFO 的自然月代理为 157.65，但使用四周前的年龄结构也达到 158.07，修正右删失后首次转出 MAE 改善，但覆盖整月赎回仅 4.22%，沿用 Stage 5.2 Hybrid。[研究报告与复现](docs/stage8_funding_research.md)

## 历史线上成绩对照

下表保留各阶段与当时 Stage 5.2 基线的差值。各次提交的成绩与文件指纹见[历史台账](results/submissions/online_submissions.json)。

| 阶段 / 模型 | 已评测提交 CSV | 天池测评成绩 | 相对 Stage 5.2 | 结论 |
| --- | --- | ---: | ---: | --- |
| **Stage 5.2 Hybrid（历史基线）** | `results/submissions/stage52/masked_p_v1_r_hybrid.csv` | **141.0157** | **0.0000** | **历史对照** |
| Stage 5.1 (`purchase_half`) | `results/submissions/stage51/v1_purchase_half.csv` | 140.9074 | -0.1083 | 历史次优 |
| Stage 7.1 (`p_only_itransformer_w10`) | `results/submissions/stage71/recommended_p_only_itransformer_w10.csv` | 140.8667 | -0.1490 | 低于 Stage 5.2 Hybrid；归档并停止现有模型融合调参 |
| 四模型融合 | `comp_predict_table.csv`（本地归档） | 140.6838 | -0.3319 | Stage 5.2 赎回底座 |
| Stage 8 (`blend_s8_tweedie_1stage_both_w25`) | `results/submissions/stage8/recommended_blend_s8_tweedie_1stage_both_w25.csv` | 139.0858 | -1.9299 | 低于 Stage 5.2 Hybrid；Stage 8.1 未产生通过筛选的候选方案，保留 Stage 5.2 |
| Stage 4 (`mixed_base_lgbm_leaf12`) | `results/submissions/stage4/mixed_base_lgbm_leaf12.csv` | 136.9298 | -4.0859 | 树模型基线 |
| Stage C (`stage52_anchored`) | `results/submissions/stage7/stage52_anchored.csv` | 136.4950 | -4.5207 | 全局等权融合后得分下降 |
| Stage 7 长周末 | `results/submissions/stage7/long_weekend_settlement.csv` | 134.0828 | -6.9329 | 仅三个日期有差异 |
| Stage 7 赎回组合 | `results/submissions/stage7/timesfm_direct_total_consensus50.csv` | 132.3999 | -8.6158 | 申购沿用 Stage 5.2 Hybrid |
| Stage 6.5 (`iTransformer` 3-seed) | `results/submissions/itransformer/best.csv` | 125.5343 | -15.4814 | Stage 6 独立模型最高 |
| Stage 6.1–6.4 独立模型 | `tabpfn_ts` / `ci_prreg` / `chronos2` / `softs` | 112.23 / 104.75 / 99.14 / 97.09 | -28.78 ~ -43.92 | 独立研究归档 |


## 阶段 A / B / C / 7.1 研究归档

`feature/ledger-bottom-up`（PR #15）完成了从用户明细账本自底向上建模到异构集成与局部残差修正的系统研究，已合并至 `main`，当时继续使用 Stage 5.2 Hybrid：

- **Stage A（明细账本拆解、周期用户分群与跨假期倍率）**：[实验报告](docs/ledger_bottom_up_experiments.md) · `src/models/ledger_bottom_up.py` · `experiments/ledger_bottom_up.py`
- **Stage B（贝叶斯硬悬崖解码与可微硬悬崖 LGBM）**：[实验报告](docs/hard_cliff_bayes_experiments.md) · `src/models/hard_cliff_bayes.py` · `experiments/hard_cliff_bayes.py`
- **Stage C / Stage 7（分目标异构集成与指数型硬悬崖校准）**：[实验报告](docs/stage7_ensemble_experiments.md) · `experiments/stage7_ensemble.py`（实测 `stage52_anchored.csv` 天池测评 `136.4950`）
- **Stage 7.1（分目标低权重融合与局部修正）**：[实验报告](docs/stage71_local_correction_experiments.md) · `experiments/stage71_local_correction.py`（实测 `recommended_p_only_itransformer_w10.csv` 天池测评 `140.8667`，低于 `141.0157`，结束该轮融合与后处理实验）

## 阶段 8 / 8.1 用户级行为建模与微观—宏观协同研究归档

`feature/user-level-behavior-forecast`（PR #17）完成了原始用户明细账本上的基于预测时点数据的直接多步预测（Two-Part、单阶段 Tweedie）及 Stage 8.1 微观—宏观协同与目标对齐研究，已合并至 `main`，当时继续使用 Stage 5.2 Hybrid：

- **Stage 8（用户级交易概率与条件金额建模）**：[实验报告](docs/stage8_user_level_experiments.md) · `src/models/stage8_user_level.py` · `experiments/stage8_user_level.py`（实测 `recommended_blend_s8_tweedie_1stage_both_w25.csv` 天池测评 `139.0858`，低于 `141.0157`）
- **Stage 8.1（用户级 Tweedie 优化与微观—宏观协同预测）**：[实验报告](docs/stage81_micro_macro_experiments.md) · `src/models/stage81_micro_macro.py` · `experiments/stage81_micro_macro.py`（该阶段未产生通过筛选的候选方案，沿用当时实测 141.0157 的历史发布）

## 实验材料

- [Stage 6.1 TabPFN-TS 独立预测](docs/stage61_experiments.md)
- [Stage A 明细账本自底向上实验](docs/ledger_bottom_up_experiments.md)、[Stage B 硬悬崖贝叶斯解码实验](docs/hard_cliff_bayes_experiments.md)
- [Stage C 分目标异构集成实验](docs/stage7_ensemble_experiments.md)、[Stage 7.1 低权重融合与局部修正实验](docs/stage71_local_correction_experiments.md)
- [数据字典](docs/data_dictionary.md)、[数据质量审计](docs/data_audit.md)
- [EDA 报告](docs/eda_report.md)、[日历口径](docs/calendar.md)
- [评估协议](docs/evaluation_protocol.md)、[阶段一结果](docs/stage1_summary.md)
- [阶段二设计](docs/stage2_design.md)、[阶段二实验](docs/stage2_experiments.md)、[阶段二总结](docs/stage2_summary.md)、[阶段二审查记录](docs/stage2_review.md)
- [阶段三研究设计](docs/stage3_design.md)、[多步特征](docs/stage3_features.md)、[开发与留出实验](docs/stage3_experiments.md)、[阶段三总结](docs/stage3_summary.md)、[补班窗口分析](docs/stage3_makeup.md)、[线上提交记录](results/submissions/online_submissions.json)
- [后续研究路线](docs/roadmap.md)

</details>
