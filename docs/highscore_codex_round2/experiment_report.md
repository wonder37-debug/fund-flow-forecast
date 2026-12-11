# 第二轮高分预测研究

**首选试投低秩 Huber 赎回候选。** 普通日融合 60%，假期及调休保护日沿用冻结赎回。固定 30 天四折综合代理平均 **+5.197**，8 月 **+2.786**，扣掉该月最大贡献日仍为 **+0.824**。它在 6 月回落 3.377，偏移窗胜率也只有 2/6，值得用有限提交额度作单目标试验。当前已知线上最高分仍是 **158.6410**。本轮五份候选线上分均待验证。

[首选 CSV](../../results/submissions/highscore_codex_round2/redeem__svd_huber__ordinary60.csv) · [外部资料索引](sources.csv) · [数学与算法说明](algorithms.md) · [候选清单与完整 SHA256](../../results/metrics/highscore_codex_round2/manifest.json)

## 线上归档与 STL 复盘

将用户报告的 **149.6218** 绑定到原首推文件的 SHA256 `cace60164311d9c9840cacfe53d9edb6b85d13e8fcbab4f435673e1d90785174`、原配置和运行清单。归档保留第一轮推荐及原预测字节。Codex STL 比线上基线低 **9.0192**。用户报告的 Gemini STL 152.6178、六渠道 158.1480 只作为独立结果。两个 STL 的线上退化说明当前样本不能依赖离线 STL 系列直接替换。9 月逐日真实值和各日官方积分未知，无法确定两种方案线上失分发生在哪些日期或具体组件。[第一轮追记](../highscore_codex/experiment_report.md) · [归档证据](../../results/metrics/highscore_codex_round2/round1_online_result.json) · [Gemini PR](https://github.com/wonder37-debug/fund-flow-forecast/pull/32)

| 50% 申购迁移的反事实 | 5 月 Δ | 6 月 Δ | 7 月 Δ | 8 月 Δ |
| --- | ---: | ---: | ---: | ---: |
| 周项＋上月水平 | +9.892 | +2.139 | +0.634 | −0.416 |
| 周项＋月项＋上月水平 | +9.892 | +1.337 | +1.749 | −2.278 |
| 周项＋节假日倍率＋上月水平 | +9.705 | +0.795 | +0.636 | −0.109 |
| 全部形状＋上月水平 | +9.705 | +1.569 | +2.275 | +0.484 |
| 全部形状＋近 28 日水平，原方案 | +9.237 | +1.815 | +6.932 | +2.316 |
| 原方案只改月量 | +0.091 | −0.119 | +6.060 | +3.741 |
| 原方案锁月量只改形状 | +9.303 | +1.141 | +2.075 | −2.528 |

这不是四个月共享的同一机制。5 月收益几乎全由形状提供，7–8 月则主要靠降低月总量。8 月申购总量相对冻结预测降 4.572%，9 月降 4.996%。8 月 31 日可见的普通日样本显示，近 21 天相对更早日期，星期校正后的申购人数对数变动 +0.035，客单价 −0.111，但 CP 普通日残差水平变化为 0。单独观察人数或客单价都不足以确认 9 月整月应下调。本轮将分项校准和日形状分开验证，未把 STL 用作选模候选。

## 新找到的历史源码

从 lemondy 的 [2015-07-06 诊断文章](https://lemondy.github.io/2015/07/06/R-%E7%BA%BF%E6%80%A7%E5%9B%9E%E5%BD%92%E6%A3%80%E9%AA%8C/) 和 [完赛笔记](https://lemondy.github.io/2015/07/23/%E5%A4%A9%E6%B1%A0%E8%B5%84%E9%87%91%E6%B5%81%E5%85%A5%E6%B5%81%E5%87%BA%E5%AE%8C%E7%BB%93/) 追到其 GitHub 仓库。首版 **b420a918** 公布了真实的 R 研究脚本和两份训练表。嵌套的月初和月末 7/14 日指示、星期哑变量、节假日和工作日均可从训练表逐列核对。代码包含 `step()`、`influence.measures()`、Breusch–Pagan 和逆残差方差加权。删除异常后的最终日期表和 `feature9.csv` 未保留，源码发布又晚于 192.232106 的截图。因此可以重算公开回归，无法把该比分绑定到某个可执行版本。[首版源码与训练表](https://github.com/lemondy/tianchi_data/tree/b420a918a28340a879437d341abfff724a9ddcca/lm)

| 作者公开训练表独立回测，单目标代理均值 | 申购 | 赎回 |
| --- | ---: | ---: |
| 源码 OLS | 168.705 | 172.120 |
| Backward AIC | 165.026 | 173.100 |
| 后期 WLS 路径 | 179.175 | 171.134 |

作者两表各 153 天，训练金额中位数约为本项目的 3.28/3.29 倍。原表 153 天没有任何一天的申购或赎回总额与本项目相同。原表隔离复算中，8 月截止的申购移除末 7 天项，赎回移除月初两项。本项目的同式筛选删除项不同。源代码中第 16 列删列会移除申购目标，赎回原表又缺周末列。复算保留目标，从日历补列，未使用作者样本训练或筛选当前候选。按当前公开样本完整 4–8 月的文章公式，申购和赎回 Breusch–Pagan p 值都约为 0.274，无法照搬作者案例的 0.03079 判定。WLS 仍保留为方法对照。[作者表审计](../../results/metrics/highscore_codex_round2/lemondy_source_audit.json) · [作者表逐折](../../results/metrics/highscore_codex_round2/lemondy_source_folds.csv)

另核对到 Jiye Qian 的 SQL/R 演示明确参考混沌队，包含 4–8 月按星期回归。其方案在本地以 `chaos_weekday` 重算，综合代理 151.76。混沌队约 182 的说法来自 lemondy 回顾，原 BBS 页面不可用，演示代码和该分数的最终提交关系无法核实。7 月线上榜与 8 月答辩最终第 2/3 名的顺序也不同，故不混用成绩。另查了作者的博客源树、公开仓库、同期选手及技术区线索，未找到其余队伍的最终模型源码。[混沌参考演示](https://qianjiye.de/2015/07/introduction-to-yushanfang) · [历史榜](https://tianchi.aliyun.com/competition/entrance/3/rankingList) · [答辩报道](https://news.mydrivers.com/1/443/443198.htm)

## 实验设计与结果

输入为第一轮已和原始本地流水核对过的版本库日表。本轮读取的额外行为数据仅为日活跃人数，未读取利率、未来活动或隐标签。固定 30 天主回测是 2014 年 5–8 月，另外保留自然月。7/31 和 8/31 缺冻结神经组件，完整 CAHE 加权分空置，独立方法和赎回仍产出。六个错开月初的 30 天窗检验起报日敏感性，使用同一截止日重估的 CP-Huber 组件为参照。这些窗相互重叠，不能视为六次独立检验。

内层设最多三个 30 天窗，需完全落在外层训练截点内。最早外层样本短而直接采用默认方法。每个内层回测重建周期率、活动及训练权重，选核不读取外层的预测月。固定代理按原工作流日误差指数映射、30% 截断，申购 45%、赎回 55%。资金总量与归一化日形状分列。极端贡献敏感性在固定原分母下扣去最大单日正贡献，保留线性替代代理以检验对评分曲线的依赖。8 月和其它历史月份都是已知资料，任何比较都不构成线上置信区间。

| 独立模型，项目样本固定 30 天均值 | 申购 | 赎回 | 综合 |
| --- | ---: | ---: | ---: |
| CAHE | 159.72 | 141.59 | 149.75 |
| CAHE-CP-Huber | 166.06 | 141.59 | 152.60 |
| CP-OLS | 155.89 | 142.76 | 148.67 |
| 项目原 CP-Huber 同窗独立拟合 | 164.95 | 149.98 | 156.72 |
| 标准化固定尺度 Huber | 161.80 | 147.90 | 154.16 |
| 联合尺度 Huber | 158.62 | 146.04 | 151.70 |
| 日期分组尺度 Huber | 159.96 | 147.67 | 153.20 |
| 相对尺度 Huber | 167.00 | 144.47 | 154.61 |
| Student-t | 162.25 | 148.92 | 154.92 |
| 近似 MM-LTS | 159.98 | 147.79 | 153.27 |
| Huber＋Tukey taper | 161.91 | 149.92 | 155.31 |
| GM 高杠杆收缩 | 162.05 | 148.18 | 154.42 |
| SVD Huber | 167.89 | 145.87 | 155.78 |
| Bootstrap 联合筛选 | 169.52 | 148.52 | 157.97 |
| Elastic Net，内层选择 | 157.18 | 146.68 | 151.40 |
| 局部加权回归 | 174.22 | 141.06 | 155.98 |
| 人数×人均金额 | 171.14 | 147.87 | 158.34 |
| lemondy 源码 OLS / AIC / WLS | 138.65 / 139.14 / 157.48 | 145.85 / 146.22 / 144.23 | 142.61 / 143.03 / 150.19 |

- **稳健损失。** 联合尺度、Student-t 和 MM 在四折没有持续优于原始 CP-Huber。相对尺度提高独立申购但压低赎回。Taper 比同标准化固定 Huber 的赎回高 2.02。首跑检出 5 月的近常量周期率被除以极小标准差后会形成伪方向。修正后完整重跑，用反例测试锁住这个边界。标准化最小范数与原 CP 的参数化在短且不满秩的设计上仍可给出不同的未来预测。6–8 月两种固定 Huber 的代理分吻合。8 月 31 日的申购设计 24 列含截距秩为 22，赎回 19 列含截距秩为 19。SVD 分别保留 17 和 15 个方向。冗余方向的系数大小不能独立解释，保留了逐列标准化系数、拟合权重和删点后重估的预测量。
- **重要观测有业务类型。** 5 月 31 日为假期，8 月截止时对赎回固定 Huber 的杠杆约 0.465，权重为 1；5 月 6 日为受保护日，删其一行的条件月量差约 −0.41%，普通日 4 月 14 日约 −0.29%。完整影响表保留日期、交易金额、日历类型、杠杆、尺度和权重。具体到 5 月 4 日调休，低秩赎回模型的杠杆为 0.9997，即使残差仅 −164 万分，冻结权重近似也会给出 +62.90% 的不稳定外推。实际删除、重算基底与拟合后，秩从 15 变成 14，独立月量只降 1.86%。仅把普通日 60% 的变化计入时，上游月量归一的差为 +0.0069%。6 月 17 日则是大额与低杠杆同时存在，删点重拟合对该归一量仅 −0.14%。这 165 次独立删一复算支持把稀有日历方向与大残差分开处理。
- **变量稳定性。** 申购删除月内组，独立申购代理由标准化固定 Huber 的 161.80 升至 170.02，删除星期组降至 153.84。两目标的删组收益方向不同。申购内部组选择在 5、6、7 月截止选 Bootstrap 组模型，8 月截止改为去星期组。Bootstrap 记录 32 个移动块的频率，Elastic Net 没有在独立综合上超越标准化固定 Huber。相关性和季节因素随窗口变化，保留单独筛选与稳健估计联合路径。
- **资金结构。** 2014 年 1–8 月观察人数中位数从 6,215 到 12,346，申购活跃人数从 4,330 到 7,791，人均申购从 88,459 分降至 33,479 分。7 月人均 29,727 分，8 月反弹。赎回 6 月人均约 307,587 分，8 月约 254,837 分。无主窗口通过变点收益门槛。45 日衰减和局部回归未形成两目标共同优势。人数×人均金额产生最有价值的结构候选，但 6 月几种赎回候选仍明显偏低，首选当月赎回 Bias −24.10%。
- **周期估计。** 同一周期构造改用 Median 或 Huber，平均综合 124.65/127.29，低于均值 135.73。仅对普通日作 Huber 周期估计得到 145.57，月度归一化 147.62。低复杂度的联合季节因子配 OLS、固定 Huber 和 MM 分别为 146.36、150.15、151.00。说明替代输入需要和稳健损失联合验证，单独以 Median 代替原估计并不改善。归一化模型的独立综合仍低于匹配固定 Huber，迁移赎回的 +2.206 多来自 7 月。

[逐日](../../results/metrics/highscore_codex_round2/daily.csv) · [逐折](../../results/metrics/highscore_codex_round2/folds.csv) · [日期类型](../../results/metrics/highscore_codex_round2/date_types.csv) · [异常](../../results/metrics/highscore_codex_round2/outliers.csv) · [重拟合](../../results/metrics/highscore_codex_round2/deletion_refits.csv) · [系数](../../results/metrics/highscore_codex_round2/coefficients.csv) · [结构变化](../../results/metrics/highscore_codex_round2/activity_summary.csv) · [内层与拟合记录](../../results/metrics/highscore_codex_round2/fit_details.jsonl)

## 可试投候选

先比较正的四折均值并要求 6–8 月至少两折改善，再依开发期平均、跨月中位数、8 月、扣单日及错开起报点结果排序。每个机制取一个。初跑排序只看开发期附近表现时会把 5 月大幅失分的短窗候选提前，已在复跑后用完整四折均值修正这个偏差。所有候选保留 158.6410 基线的申购原字节。申购有加权局部回归和周期联合估计值得保留观察，匹配迁移证据相对较弱，本轮候选全部优化赎回。

| 候选 | 5 / 6 / 7 / 8 月综合 Δ | 平均 Δ / 8 月扣单日 | 偏移窗组件胜次 / 中位差 | 9 月赎回总量 / 日形状距离 |
| --- | ---: | ---: | ---: | ---: |
| [低秩 Huber 普通日 60%](../../results/submissions/highscore_codex_round2/redeem__svd_huber__ordinary60.csv) | +8.27 / −3.38 / +13.11 / +2.79 | **+5.20 / +0.82** | 2/6 / −2.82 | +0.53% / 0.97% |
| [Huber＋Tukey 普通日 60%](../../results/submissions/highscore_codex_round2/redeem__huber_taper__ordinary60.csv) | +7.85 / −4.11 / +15.32 / +1.34 | +5.10 / −0.25 | 2/6 / −0.19 | −0.02% / 1.15% |
| [人数×人均普通日 60%](../../results/submissions/highscore_codex_round2/redeem__activity_two_part__ordinary60.csv) | +9.49 / −4.38 / +11.89 / +1.98 | +4.74 / +0.44 | 3/6 / −1.09 | +0.71% / 1.09% |
| [lemondy 源码 WLS 30%](../../results/submissions/highscore_codex_round2/redeem__lemondy_source_wls__blend30.csv) | +8.07 / +3.99 / +6.41 / −2.01 | +4.11 / −2.95 | 2/6 / −12.16 | +1.52% / 0.87% |
| [月归一化稳健周期 60%](../../results/submissions/highscore_codex_round2/redeem__phase_normalized__blend60.csv) | −4.15 / −1.10 / +13.64 / +0.44 | +2.21 / −1.46 | 3/6 / −1.28 | +1.39% / 1.88% |

- **优先低秩 Huber。** 通过降秩消除不稳定日历方向，8 月赎回代理比冻结基线多 5.07，WAPE 16.11%，坏日率 23.33%。8 月周末组和工作日组的综合代理分别 +5.78、+1.50，各组按均分 ×30。7 月及工作日节前分布跨窗口变化较大，线上风险主要为少量特殊日影响和赎回水平漂移。
- **优先验证的不同机制是人数×人均金额。** 两个分量单独拟合，常规交易日重新预测，8 月的最大贡献日剔除后仍赢。高峰月的单笔金额可能突变，虽然近月人数形状更稳定，单靠活跃增长无法抵消客单价走弱。
- **Taper 是近乎保持月量的稳健备选。** Huber 与 Tukey 的组合把强残差保护在非零权重，8 月最大贡献日剔除后略降。lemondy WLS 结合公开变量与逆方差重估，6 月有收益但错开起报点较脆弱。归一化周期版本对日形状改动最大，6–8 月的赢面主要由 7 月推高。后两者适合作机制对照。
- 低秩、taper 和两分量的普通日替换权重达 60%，并非仅改 Huber 的小数阈值。各自都观察到大于 1.5 的本地平均增益，支持探索突破 160。165/168 依赖线上样本的日期分布与积分敏感性，当前证据不足以量化达到这些档位的概率。尤其不能把四折平均离线差加到 158.6410 来估算新分。
- 非目标字段逐字节验证。候选及 SHA256 在 [清单](../../results/metrics/highscore_codex_round2/manifest.json)，所有未入选和短窗失败保留在 [排名](../../results/metrics/highscore_codex_round2/candidate_ranking.csv) 与 [偏移窗结果](../../results/metrics/highscore_codex_round2/offset_folds.csv)。

## 复现与验证

在 PR #33 的独立 worktree 根目录执行。实验使用已追踪日表与冻结预测文件，主实验不需要外部源码或 GPU。

~~~powershell
python -m pip install -r requirements-stage3.txt
$env:PYTHONUTF8 = '1'
$env:MPLBACKEND = 'Agg'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m experiments.highscore_codex_round2 --out data/cache/round2_metrics --submissions data/cache/round2_submissions
python -m experiments.verify_highscore_codex_round2 --replay-metrics data/cache/round2_metrics --replay-submissions data/cache/round2_submissions
python -m experiments.highscore_round2_influence --metrics data/cache/round2_metrics --out data/cache/round2_deletion_refits.csv
git clone https://github.com/lemondy/tianchi_data.git data/cache/lemondy_audit
git -C data/cache/lemondy_audit checkout --detach b420a918a28340a879437d341abfff724a9ddcca
python -m experiments.audit_lemondy_round2 --source data/cache/lemondy_audit/lm --out data/cache/round2_author_audit
python -m pytest -q -rs
~~~

正式 CPU 环境为 Python 3.13.5、NumPy 2.2.6、SciPy 1.15.3、pandas 2.2.3、scikit-learn 1.7.2 和 statsmodels 0.14.5。生成 3,192 条主逐折记录和 330 条错开起报日逐折记录。完整验证复算 40 个关键折的代理、误差和删一日指标，并与冻结原始 STL 的整数申购预测逐日核对。主实验独立运行的 20 个结果和候选文件字节一致，作者表逐折及 165 次删一重拟合也分别复跑并核对字节。通过未来交易与活跃人数扰动测试，合计 453 个测试通过、1 个 CUDA 用例跳过。[运行日志](../../results/metrics/highscore_codex_round2/run.log)
