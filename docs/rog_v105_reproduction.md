# Roge-hyj v105 复现

冻结原作者 `v40a_moderate.csv` 后，独立实现的 16 步规则生成了 `v105_exact.csv`。30 天申购与赎回的 **60 个整数值全部一致**，LF 字节与上游 Git blob 相同。原作者发布该文件的天池得分为 **167.3019**，用户独立实提了同一原版文件并确认得分。本报告从原始交易训练的 `v105_end_to_end.csv` 对应提交 `078a2df`，用户报告天池实测 **91.8402** 分。[v105 原件](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/results/v105_restore_22_purchase.csv) · [精确版](../results/submissions/rog_v105/v105_exact.csv) · [实测端到端版](https://github.com/wonder37-debug/fund-flow-forecast/blob/078a2df7f0d38c9688d9504825c0d44d7e2cb53a/results/submissions/rog_v105/v105_end_to_end.csv)

## 上游证据与实际演化路线

参考仓库固定在 `f61a4ba1698071688d72010c69aead26bcfc1e69`。`results/tc_comp_predict_table.csv` 与 `v31_200plus.csv` 的 Git blob 相同，SHA256 为 `fad994d0bfbbd2c367d483a5e15040cd3a2d4587c8f942b3c58e659b0dd4f80e`。`results/v40a_moderate.csv` 与高级 Notebook 内嵌的 60 个基线金额一致。高级 Notebook 的规则与版本链一致，其中第 5 步的合计基准是 v53。独立实现的 11 个版本节点均通过 Git blob SHA256 验证，并逐文件对照了上游 checkout。Windows checkout 的 CRLF 在读取时归一化成上游 blob 的 LF。[README](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/README.md) · [高级 Notebook](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/phase3_advanced_tutorial_pseudo.ipynb) · [校验清单](../results/metrics/rog_v105/run.json)

| 实际祖先 | 引入的调整 | 上游记录的天池分 |
| --- | --- | ---: |
| v40a | 冻结融合基线，训练入口缺失 | 未核实 |
| v53 | 季末赎回和调休周日申购降幅，转移至 15–19 日 | 148.5329 |
| v56 | 15 日薪资增加、普通周末降低并平衡净变动 | 149.2324 |
| v58 | 中秋后 9 日申购反弹 | 152.7669 |
| v60 | 24 日 IPO 赎回峰值和 30 日季末申购降幅 | 153.2967 |
| v71 | 从 v57 引入节前赎回转移、19 日薪资、月初小幅调低 | 153.9821 |
| v73 | 28 日双目标降低，转移至 25、26 日 | 157.4080 |
| v93 | 20 日周六申购降低 | 160.8975 |
| v94 | 20 日周六赎回恢复 | 163.7188 |
| v100 | 去除 11 日两个目标的薪资外溢 | 165.2303 |
| v103 | 恢复 12 日申购 | 166.0424 |
| v105 | 恢复 22 日周一申购 | **167.3019** |

表内中间分数来自 `STRATEGY_153.md` 或后续脚本对父版本的记载，属于作者报告。代码中的资金行为解释是对具体日期的假设，线上分数差也只能衡量整份 CSV。[策略记录](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/STRATEGY_153.md) · [版本脚本及结果](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/tree/f61a4ba1698071688d72010c69aead26bcfc1e69)

| 旁支 | 公开材料记录 |
| --- | --- |
| v31、v40a | 有冻结预测。公开 Git 记录从导入快照开始，缺少生成这两份 CSV 及中间版本的代码。 |
| v54–v55、v57、v59、v61–v63 | 分别探测节前赎回与调休、周末与薪资、IPO 解冻、交易结构和局部日期修复。v71 从 v57 取部分修正，直接父版本为 v60。 |
| v64–v67、v69–v70 | 用用户最大申购额分大额与普通用户，观察 IPO 暴露，尝试分群统计与城市 LightGBM。v69 用 2014 年 3–7 月拟合，按城市日预测 8 月再加总，作者报告约 4.29/10，对比统计线约 5.30/10。部分分群和搜索代码使用 8 月标签或全历史划组，只能支持探索结论。 |
| v72、v74–v80 | 尝试 IPO 解冻、假日前一日下调、仅削减调休日、去除疑似 IPO 或 DOM 异常、加大 28 日幅度、季末赎回下调。公开策略记录有回退，例如 v72 得 150.9843，v74 得 156.7503，v79 得 156.3892。 |
| v81–v82 | v81 在 8 月标签上搜索同星期窗口、DOM 系数和水平倍数，并用该月实际均值校准该月预测。v82 用 8 月历史推 9 月，采用该统计分支再添加近似 v73 的规则。本轮用原始交易重跑 v82，60 值与 v82 归档一致，与 v40a 的申购、赎回平均绝对金额差分别为 3,893 万、4,583 万分。 |
| v83–v92 | 测试薪资微调、分段搜索、A 股相关性与趋势、撤回节前挪移、整体缩放、中秋窗口升降。v85/v87 包含同期股市研究，v87 记录为 150.6219。 |
| v95–v99 | 从 v94 出发，分别调整 27 日、28 日、17 日、30 日及全局系数，v100 从 v94 直接出发。 |
| v101–v102、v104 | v101、v102 都从 v100 出发，分别尝试恢复 10 日赎回、降低 16 日赎回。v103 直接读取 v100。v104 整体微升后，v105 直接读取 v103。 |
| v106–v107 | 在 v105 上分别探索 29 日申购、19 日薪资。当前公开材料无法核实两者线上分数。 |

README 介绍的 16 日 IPO 污染修正属于 **v102**。v105 在 9 月 16 日的赎回为 **362,107,124 分**，与 v100 一致。上游多个脚本都会覆盖默认提交文件，定版依据是版本脚本读入的父 CSV 和归档数值。[v102 脚本](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/v102_purge_16_ipo_redeem.py) · [v103 脚本](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/v103_restore_12_purchase.py) · [v105 脚本](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/v105_restore_22_purchase.py)

## 16 步 Expert System

下表用 P 表示申购、R 表示赎回，日号均为 2014 年 9 月。每步读取前一步已更新的整数值。乘法用 IEEE 754 float64 和 `np.rint`，半数向偶数取整。划拨额用 `int` 向零截断，因此部分守恒步骤会留下几分的余数。

| 步 | 规则 | 划拨或依赖 |
| ---: | --- | --- |
| 1 | R29、R30 × 0.95 | 预留两日原 R 合计的 5% |
| 2 | P28 × 0.90 | 预留原 P28 的 10% |
| 3 | 把步骤 1、2 的预留分别平分给 15–19 日 | 形成 v53 |
| 4 | P15 × 1.10 | 基于 v53 的已划拨值 |
| 5 | P/R 的 13、14、20、21、27 日 × 0.95 | 把 **v53 合计减当前合计** 分给 16–19、22、23 日，含步骤 4 的申购增加 |
| 6 | P9 × 1.10 | 从 16–18 日等额扣除原 P9 的 10% |
| 7 | R24 × 0.95 | 原 R24 的 5% 平分至 16–18 日 |
| 8 | P30 × 0.95 | 原 P30 的 5% 平分至 16–18 日 |
| 9 | R3 减 20,000,000 分，R4 加同额 | 节前赎回转移 |
| 10 | P19 加截断后的 8% | 从 16–18 日等额扣除 |
| 11 | P1 减截断后的 1.5% | 等额移至 16–18 日 |
| 12 | P/R28 各 × 0.92 | 步骤 2 后的 P28、未下调的 R28 各取 8%，平分至 25、26 日 |
| 13 | P20 × 0.85，R20 × 1.15 | 分别对应 v93、v94，叠加在步骤 5 后 |
| 14 | P11 × 0.85，R11 × 0.90 | v100 |
| 15 | P12 × 1.10 | v103 |
| 16 | P22 × 1.05 | v105 |

## 从历史交易重建 v40a

公开资料能够核实统计与规则机制。基础 Notebook 用 30、35 日滞后和两项从 30 日前结束的滚动均值，权重依次为 0.35、0.25、0.25、0.15，随后以星期、DOM、周末及月首尾分组校准。高级 Notebook 的可执行训练部分只有两个 Ridge，`alpha=10`、展示的 Ridge 融合权重为 `0.0`，训练滚动均值也包含当日标签。该 Notebook 最终从冻结矩阵起跑。README 和高级 Notebook 提到 ARIMA、树模型或用户分群，公开仓缺少 v40a 的训练入口 `phase3_best.py`、成员预测、融合权重、分群口径、特征快照以及事件覆盖参数，无法把这些说明唯一映射到 v40a。v82 的实际产物进一步证实公开统计分支无法直接导出 v40a。[统计 Notebook](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/phase3_statistical_baseline_tutorial_en.ipynb) · [v82 源码](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/v82_algorithmic_peak.py)

- **数据与时间切分。** 流式读取 `user_balance_table.csv` 的日期与两个总金额列，按日整数求和。完整历史为 2013-07-01 至 2014-08-31 共 427 天。每个自然月从上月底截断金额序列，日历使用仓库已记录的节假日与调休。原始文件和 CAHE 对照均有 SHA256。[运行清单](../results/metrics/rog_v105/run.json)
- **可追溯的统计成员。** 采用 v82 的同星期基座，40% 为最近 4 个同星期观测的指数加权均值（衰减 0.75），60% 为同星期历史中位数。按历史逐日起报残差计算 DOM 中位数比值，并用 `1 + 0.40 × (ratio − 1)` 收缩。有历史同节日时，转移其锚点前后四天的异常比值，收缩 0.60、截断于 `[0.75, 1.35]`，9 月使用 2013 年中秋。月预测水平校准到上月可观测日均的 0.97 倍。每个历史比值的分母只使用当日前记录，回测校准使用上月已知均值。逐月版避免了 v81 搜索时用目标月实际均值的评估污染。
- **重新构建的训练成员。** Ridge、Random Forest 和 LightGBM 各独立拟合两个目标（2014-03-01 至各折 cutoff）。用两个目标的 1、2、3、7、14、21、28、30、35、42 日滞后，3、7、14、21、30 日滞后窗口的均值、中位数与标准差，7 对 30 日趋势及已知日历。递推只回填本成员预测。Ridge 在标准化后用 `alpha=10`。两个树成员均用单线程和 seed 42，Random Forest 使用 192 棵深度最多为 5 的树，LightGBM 使用 300 轮 L1 boosting、学习率 0.05、15 叶。季节 ARIMA 使用 `(1,0,0)×(1,0,0)₇`。
- **重新构建的融合。** 固定统计成员 80%，另外四个成员各 5%，以 v40a 所述的统计主导架构为依据。这组权重和超参数由本实验指定，没有拟合 9 月冻结 CSV、9 月市场走势或任何线上反馈。融合后一次取整，再执行全部 16 步。9 月 24 日对应的 IPO 异常在 v40a 中已经存在，公开材料没有给出冻结基线的显式事件输入或覆盖公式。本实现从截止日前交易和可知日历产生基线，仅在后处理执行原规则的 5% 下调。[模型源码](../src/models/rog_v105.py)

## 历史滚动与消融

沿用仓库四个完整自然月折。指数 cliff 代理对逐日绝对相对误差 `e ≤ 0.30` 赋 `10 × exp(−e/0.25)`，其余为 0。每目标取逐日均值乘 30，再以申购 0.45、赎回 0.55 加权。线性 cliff 对应上游部分实验的 `10 × max(0, 1 − e/0.30)`，也按 300 分口径入表。两者均为离线代理。另记录 WAPE、合计偏差、超 30% 天数比例以及逐日预测。

| 目标月 | 统计成员 | 重建融合 | 融合 + 16 步 DOM 移植 | 规则增量 | 完整 CAHE-CP-Huber |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 月 | 157.833 | 161.859 | 152.845 | −9.014 | 150.172 |
| 6 月 | 116.567 | 120.036 | 121.046 | +1.010 | 140.681 |
| 7 月 | 140.782 | 143.097 | 138.891 | −4.206 | 缺全月预测 |
| 8 月 | 171.670 | 173.664 | 163.708 | −9.956 | 缺全月预测 |

7、8 月 CAHE 的可比全月数据只有 CP-Huber 申购组件，代理分 **143.613 / 175.227**。对应重建融合申购为 **158.032 / 199.215**，规则后为 **156.574 / 181.237**。5、6 月使用现有完整历史融合预测，逐日核对了 CAHE 归档的申购实际与流水汇总。原版 v40a、v105 只有 9 月预测，无法为它们计算历史同折代理。9 月没有公开真实标签，仅比较预测差。历史折和规则消融属于回顾性实验。[CAHE 归档口径](cahe_purchase_huber.md) · [逐折指标](../results/metrics/rog_v105/backtest_folds.csv) · [逐日预测](../results/metrics/rog_v105/backtest_daily.csv)

- **模型消融。** 运行六个单模型对照和五组融合成员逐一删除并重归一化。固定融合比纯统计在四折分别提高 4.026、3.469、2.315、1.994。移除统计成员后，6 月提高 6.049 分，5、7、8 月分别下降 5.821、1.882、5.475。
- **规则消融。** 固定每折同一重建基线，按日号移植全部规则，并逐一删除 16 步重跑。9 月专用日期、星期和事件的对应关系在历史月会变，结果是跨月压力测试。删除第 5 步在四折分别增加 5.123、0.047、0.846、5.435 分。删除第 14 步在 5–7 月分别损失 3.093、0.962、4.199 分，在 8 月提高 2.623 分。两种消融均包含与其余规则的相互作用，实验结果没有用于改写 9 月的精确链。

## 9 月差异与线上证据

| 候选 − 对照 | 申购平均绝对差（分） | 赎回平均绝对差（分） | 平均绝对相对差 P / R |
| --- | ---: | ---: | ---: |
| 原版 v40a − 原版 v105 | 11,916,550 | 10,994,229 | 4.85% / 4.00% |
| 精确版 − 原版 v105 | 0 | 0 | 0.00% / 0.00% |
| 重建基线 − 原版 v40a | 35,521,120 | 37,387,439 | 12.64% / 13.45% |
| 端到端版 − 原版 v105 | 35,001,441 | 36,987,738 | 12.68% / 13.45% |
| 原版 v105 − CAHE-CP-Huber | 24,443,492 | 27,286,579 | 9.40% / 10.01% |
| 端到端版 − CAHE-CP-Huber | 43,264,810 | 37,272,324 | 16.20% / 14.69% |

重建基线的总量比 v40a 少 **8.08% / 6.89%**，应用规则后与 v105 的偏差为 **−8.20% / −6.92%**。偏差在模型层已经形成。原版 9 月 24 日赎回基线为 423,060,164 分，重建统计成员约 290,874,377 分，五成员各自约为 2.75–2.94 亿分。用同一条 5% 下调规则，最终差额仍达 127,002,339 分。9 月 4 日的申购差达全月最大值 117,852,571 分。当天原版基线为 342,126,175 分，重建统计成员约 212,091,243 分，步骤 9 调整的是赎回。这些对照定位了水平校准、节日转移与事件峰值重建的主要误差，公开记录不足以确定原作者对应参数。[9 月逐日和成员预测](../results/metrics/rog_v105/september_daily.csv) · [差异汇总](../results/metrics/rog_v105/september_differences.csv)

原版 v105 的天池实测 **167.3019**，CAHE-CP-Huber 实测 **158.6410**，相差 **8.6609** 分。精确版交付文件与线上 167.3019 对应的公开文件完全一致。原版 v40a 的线上分数尚未核实。历史压力测试未显示将原本为 9 月选出的规则整体跨月复用可稳定提高离线代理分。[上游 README](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/README.md) · [仓库线上成绩台账](../results/submissions/online_submissions.json)

用户于 2026-12-12 报告两份同名 CSV 的天池实测成绩。已逐一核对 GitHub blob 字节、提交格式和 SHA256。两份文件的 60 个预测金额均不同，分数相差 **34.3788**。

| 提交 | SHA256 | 用户报告的天池实测分 | 相对 CAHE-CP-Huber |
| --- | --- | ---: | ---: |
| [078a2df](https://github.com/wonder37-debug/fund-flow-forecast/blob/078a2df7f0d38c9688d9504825c0d44d7e2cb53a/results/submissions/rog_v105/v105_end_to_end.csv) | `55e75ec9ea75b8a3d39dd3f55786fc3a5f8d231cfdbe8ade87ec647b76943cf2` | 91.8402 | −66.8008 |
| [f422e71](https://github.com/wonder37-debug/fund-flow-forecast/blob/f422e71ef1cc23479d0784024a7b52e5e933b5ed/results/submissions/rog_v105/v105_end_to_end.csv) | `553e2d9923919c09ca6d3c9277f493dd9e6eaace9ccac33d8ec734286b4bdf14` | 126.2190 | −32.4220 |

本报告中的端到端训练、历史滚动回测和消融均对应 `078a2df`。`f422e71` 仅作为独立线上对照记录。两份端到端 CSV 的天池表现都低于 CAHE-CP-Huber。

## 运行与验证

在仓库根目录使用 Python 3.13.5。精确模式只需 `requirements.txt` 中的 NumPy、pandas 及仓库内冻结基线。原始数据模式安装 `requirements-stage3.txt`，从天池下载 `user_balance_table.csv` 放在 `Purchase Redemption Data/`，或用 `--raw` 指定已有文件。可用 `--sample` 一并验证竞赛样例。两个 CSV 都输出 20140901–20140930 三列、无表头、非负整数分。

```powershell
python -m pip install -r requirements-stage3.txt
$env:PYTHONUTF8 = '1'
$env:MPLBACKEND = 'Agg'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m experiments.rog_v105 --mode exact --submissions data/cache/rog_v105_exact
python -m experiments.rog_v105 --mode all --submissions data/cache/rog_v105/submissions --metrics data/cache/rog_v105/metrics
python -m pytest -q tests/test_rog_v105.py
```

可在任一命令传入 `--reference-dir <上游固定提交的 results 目录>`，逐一对照 11 份原件。`v105_exact.csv` 的 SHA256 为 `7972217a938a2ed89dc7821ba39fa382188be52edc1202fb0a501f4bb9cc7a66`，`v105_end_to_end.csv` 为 `55e75ec9ea75b8a3d39dd3f55786fc3a5f8d231cfdbe8ade87ec647b76943cf2`。环境版本、输入及输出文件指纹见运行清单。[运行清单](../results/metrics/rog_v105/run.json) · [测试](../tests/test_rog_v105.py)

全量 pytest **427 通过、1 跳过**，跳过项需要 CUDA。新增 7 个用例覆盖冻结回放、v56 的净额分摊、半数取整、提交格式、流水聚合、双目标滞后与五成员的未来标签扰动。新增 Python 文件通过 Ruff。训练与历史评估独立运行两次，两份提交 CSV、逐日回测与逐折消融结果的字节一致。
