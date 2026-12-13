# CAHE 第二轮多候选实验

## 2026-12-13 用户报告的天池实测

三份文件均已按 f4e969e 的 SHA256 对照[成绩台账](../results/submissions/online_submissions.json)。本节追加在原筛选完成后，下文保留当时的排名、风险判断和负结果。

|提交|实测|相对 CP-Huber 158.6410|
|---|---:|---:|
|[S_rest_and_salary](../results/submissions/cahe_candidates/S_rest_and_salary.csv)|158.1239|−0.5171|
|[S_flat_25](../results/submissions/cahe_candidates/S_flat_25.csv)|157.8715|−0.7695|
|[S_joint_events](../results/submissions/cahe_candidates/S_joint_events.csv)|**160.0984**|**+1.4574**|

原先人工推荐首选 rest_and_salary，实际由分级第一的 joint_events 胜出。flat_25 在三个月和六个周折都改善，线上反向。三份实提的 25 日申购相同。相对 flat_25，joint_events 只改 8、28 日赎回，分差为 +2.2269，无法拆出两天各自的贡献。rest_and_salary 只另改 13、14、15、27 日申购，分差为 +0.2524。这两组差值直接来自同口径实测。旧 CP-Huber 原件有小数分，flat_25 与它之间还含取整影响。

### 推算与后续实测

后续用户实提 rest_salary_calendar_no25 得到 **161.1203**，与先前推算一致，已经移入实测台账。下列为提交前的原始推算记录，A_calendar_redeem 仍未核实。

假设不同日期及目标的得分可以相加，且基线取整影响可忽略，下列算式提供验证预期。显示分数有四位小数舍入。推算本身不计入实测排名。

- [A_calendar_redeem](../results/submissions/cahe_candidates/A_calendar_redeem.csv) 只将 joint_events 的 25 日申购由 288022775 恢复到 303181868 分，推算 158.6410 + 2.2269 = **160.8679**。这是检查 25 日影响的最小对照。
- [rest_salary_calendar_no25](../results/submissions/cahe_online_followup/rest_salary_calendar_no25.csv) 保留上述赎回，再叠加四项申购差额，推算 160.8679 + 0.2524 = **161.1203**。这是获知线上结果后组合的文件，无独立验证。用 `python -m experiments.cahe_online_followup --out data/cache/cahe_no25` 导出到新目录。

## 提交前的筛选记录

[预设分级协议](cahe_candidates_protocol.md) · [候选目录](../results/submissions/cahe_candidates) · [全部排名和 SHA256](../results/metrics/cahe_candidates/ranking.csv) · [逐项指标](../results/metrics/cahe_candidates/summary.csv) · [逐折结果](../results/metrics/cahe_candidates/folds.csv) · [改动金额](../results/metrics/cahe_candidates/changes.csv)

## 决策和消融

共 64 组含基线，63 种机制或组合产生 59 份不同的 9 月文件，S 级 6 份、A 级 31 份、B 级 22 份。12 种方案满足上一轮的全部数值条件。每份输出都是 20140901 至 20140930、整数分、无表头，先将有小数分的原基线按最近整数取整，恰好一半取偶数。候选名称、级别和预测对应关系以 ranking.csv 为准。同预测文件的实验仍单独计分，duplicate 标记重复项，file 指向排序靠前的同字节文件。目录内含负对照，不建议批量实提。

各月前 30 天及七个周度起点的 cliff 增量如下。月均只用 6 至 8 月，5 月诊断。所有增量都是相对同起点基线的离线分差。双支持指在对应金额上同时缩短到两份参考的绝对距离，任一参考被越过后可能反而更远。两个参考可能相关，均非真实标签。

|方案|5 月|6 月|7 月|8 月|月均|周均|周折胜数|9 月双支持 / 双冲突 / 分歧|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|S joint_events|−0.254|+1.044|+0.486|+0.840|+0.790|+0.479|6/7|3 / 0 / 0|
|S weekend_25|−0.254|+1.302|−0.252|+2.482|+1.178|+1.663|7/7|2 / 0 / 2|
|S rest_and_salary|−0.684|+1.529|+0.132|+3.162|+1.608|+2.207|7/7|2 / 0 / 3|
|S flat_25|−0.254|+0.671|+0.486|+0.840|+0.666|+0.479|6/7|1 / 0 / 0|
|S pay15_25|−0.684|+0.897|+0.870|+1.520|+1.096|+1.023|7/7|1 / 0 / 1|
|S weekend_purchase|0|+0.631|−0.737|+1.642|+0.512|+1.184|7/7|1 / 0 / 2|
|A calendar_mix|−0.369|+2.169|+0.506|+3.832|+2.169|+2.607|7/7|2 / 1 / 3|
|A pay_late（#37）|−0.115|+0.397|+0.476|+0.941|+0.605|+0.668|7/7|0 / 2 / 1|

**人工试验的先后次序**考虑到一个总分难以区分多个改动的贡献，可以按要回答的问题选择。

- 侧重申购组合时先试 rest_and_salary。9 月 13、14、27 日普通周末申购有限下调，15 日申购提高，25 日申购降低 5%。三个月加权 MAPE 下降 0.197 个百分点，大误差率不变。周折合并重复日期再扣最大正贡献仍有 +3.848。风险在 5 月下降、7 月改善小、14/15/27 日两参考意见不一。它与 weekend_25 仅差 15 日，和 pay15_25 仅差普通周末。
- 侧重归因时从 flat_25 开始，只将申购 303181868 分调到 288022775 分。该日号来自已看过的预测差异，证据只有三个主要月份。按成熟月内残差估计的 learned_25 改幅为 −4%，月均 +0.301、周均 +0.215，作为不同估计方法的对照。
- joint_events 在预设排序中第一。相比 flat_25 再改赎回，9 月 8 日 166407385 → 179719976 分，28 日 379601264 → 341641138 分。可用 A_calendar_redeem 独立对照这两笔。七个周折均未覆盖这两种事件，周折改善全部来自 25 日申购。即使组合过关，也无法单独确认这两笔赎回。下文记录了相反的日历证据。
- [A_calendar_mix.csv](../results/submissions/cahe_candidates/A_calendar_mix.csv) 仅比 rest_and_salary 多改 22 日申购，325439459 → 341711432 分。它的平均代理分更高，但此项同时远离两份参考。保留为检验离线与线上反向的探索候选。原 pay_late 在 25 日也有冲突。

## 自主建模与时间边界

使用仓库的 427 天交易日汇总和节假日日历。每折从截止日前的历史重拟合 CP-OLS 与 CP-Huber，核对 iTransformer 和 MLP 的同起点五种子归档均值，从 Stage 5.2 赎回预测重算 WHC。神经部分沿用冻结结果。复用 [#37 的评估方法](cahe_route_a.md)，避免为 7、8 月 31 日补造神经预测。cliff 对相对误差 e 不超过 30% 的金额给 10 exp(−4e) 分，其余为零，申购和赎回各占 45% 和 55%。分数不能直接加到 158.6410。旧模型筛选和此前探索已使用这些日期，周折相互重叠，无独立留出。

- 继承普通周末最近 8 个同星期中位数、4/12 样本对照、调休工作日混合、15/20/25 日提前或顺延假设、假期末日与恢复、季末和多模型分歧机制。新增分目标对照，普通周末只收缩正偏差一半，上限 5%。pay_15_20 取消 25 日发薪项，pay15_25 只保留 15 日顺延和 25 日申购下调。优先级逐金额执行，重叠不连乘。月末为自然月最后两天，30 天窗口未覆盖的 31 日不计。
- 统计锚点向普通同星期最近 8 次中位数移动四分之一，限幅 5%。工作日假期末日赎回向 75% 普通周末和 25% 工作日水平的混合值移动一半，限幅 8%。调休周日赎回仅向普通周末水平收缩，最多 10%。参照分别取起报前 8 个普通周末日和 20 个普通工作日的中位数。季末方案使用历史季度末两天与前 28 天中位数之比，另列普通月末对照。
- 残差取已揭示实际值 / 当时预测 − 1，截断到 ±30%。只用月初起报的前 30 天，周折不会进入训练。周折可以使用该月初已经发布、到当前起点前已兑现的部分。按星期或日号取中位数并乘 n/(n+4)，另训 Ridge（α=15）使用星期、日号、调休、假期与前后窗口、顺延日和季末。Ridge 修正取预测偏差 35%，三种模型均限幅 4%，少于 20 行时回退基线。9 月共 120 条可用记录，见 [origins.csv](../results/metrics/cahe_candidates/origins.csv)。
- 星期残差只改申购有月均 +1.406、周均 +0.612，但会改全部 30 天，9 个金额出现双冲突。按日号双目标残差月均 +1.937、周均 −1.892，双目标 Ridge 分别 −0.977、−2.899。仅看月均会遗漏明显风险。

### 补充压力测试

分级完成后，重新训练 5 月 1 日至 8 月 2 日的 94 个逐日起报 CP-Huber 申购分支，核对 [#37 的有效性清单](../results/metrics/cahe_route_a/rolling_origins.csv)。5 月 3、4、5、6、8、11、12 日存在非正预测，排除整个配对窗口。其余 87 折只计申购加权贡献，不借用其他起点神经预测。测试项不依赖赎回预测，双列接口用前 28 天赎回中位数填入，赎回不计分。

|规则|平均加权分差|改善窗口|
|---|---:|---:|
|calendar_mix|+2.211|82/87|
|rest_and_salary|+1.735|78/87|
|weekend_25|+1.413|76/87|
|weekend_purchase|+1.042|78/87|
|pay15_25|+0.693|73/87|
|pay_late|+0.529|79/87|
|flat_25|+0.371|71/87|
|pay_early_20|+0.172|45/87|

[逐起点结果](../results/metrics/cahe_candidates/rolling_probe.csv)重复使用同一批真实日期，不能视为 87 次独立实验。另查[稀疏事件](../results/metrics/cahe_candidates/rare_dates.csv)，4 次调休周日赎回均高于起报前工作日中位数。2014 年 5 月 4 日为 41322 万分，参照为 27484 万分。5 个工作日假期末日中，有 3 个高于起报前普通周末中位数。规模变化和假期类型不同，不能据此确定 9 月调休与中秋的方向。故保留机器排序，也给出不涉及这些赎回修正的人工首选。

## 公开方案的有效信息与边界

[Roge 源码快照](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/tree/f61a4ba1698071688d72010c69aead26bcfc1e69) 的 v105 由用户实提确认 167.3019，其他节点成绩来自作者脚本与 [STRATEGY_153.md](https://github.com/Roge-hyj/Purchase-Redemption-Challenge-Baseline-/blob/f61a4ba1698071688d72010c69aead26bcfc1e69/STRATEGY_153.md)。[Lebmar Phase 3](https://github.com/Lebmar/fund-flow-prediction-tianchi/blob/5ab791cb720eb49db49fe252452c8b6cbd26ddff/src/Phase3_project.ipynb) 的 162.0652 为作者报告，使用此前已复跑并核对指纹的 Round80。两者依赖部分冻结预测。[赛题介绍](https://tianchi.aliyun.com/competition/entrance/231573/introduction)未明确说明能否直接融合他人提交。本实验先生成预测，再用两份文件相对 CAHE 的差额给候选分级。没有把外部金额输入模型或拼入提交。日历假设与候选选择受公开结果启发，不能声称盲测。

从脚本识别显式读取的预测 CSV，核对 46 份子文件、20 个有成绩的节点、19 个可计算分差的版本对。v61 将部分 v60 预测覆盖到新模型上，父文件只表示输入依赖。无成绩版本留空。详见 [lineage.csv](../results/metrics/cahe_candidates/reference/lineage.csv)、[edits.csv](../results/metrics/cahe_candidates/reference/edits.csv) 和 [gaps.csv](../results/metrics/cahe_candidates/reference/gaps.csv)。

|版本对|实际变化|作者分差|对本轮的意义|
|---|---|---:|---|
|v56 → v58|9 日申购与 16–18 日再分配|+3.5345|保留恢复日对照，无法给单日记满收益|
|v71 → v73|28 日双目标下调，25、26 日再分配|+3.4259|分离调休和月末，不强制守恒|
|v71 → v75|27、28 日共四个金额|−0.3605|不能视为只去掉再分配的干净对照|
|v71 → v78|25、26 日四个金额上调|+1.7063|实际父文件为 v71，不能按相对 v73 的降幅解释|
|v73 → v79|另动 3、4 日赎回，共八个金额|−1.0188|不单独归因于 28 日降幅|
|v73 → v83|15、19 日申购共同上调|−1.7455|独立检查提前与顺延|
|v73 → v93 → v94|20 日申购、赎回各一笔|+3.4895、+2.8213|CAHE 原本已接近两份参考，避免再次定额修正|
|v94 → v100|11 日两个目标|+1.5115|独立检验 11 日申购锚点|
|v100 → v103 → v105|12、22 日申购各一笔|+0.8121、+1.2595|22 日原作者从较低水平上调，CAHE 已高于两份参考|

两份参考相对基线同向偏离至少 10% 的九格均检查了历史机制。8 日赎回、25 日申购、28 日赎回进入 joint_events。11 日申购的锚点月均 +0.056，19 日提前发薪周均 −0.124，25 日赎回锚点月均 −0.075，30 日所在季末申购周均仅 +0.024。16 日申购与 24 日赎回的同星期锚点均出现双冲突。完整保留这些差异，不对无证据的日期直接替换金额。

## 复现

在本 PR 根目录用 Python 3.13 执行。选择未存在的输出路径。

```powershell
python -m pip install -r requirements-stage3.txt
python -m experiments.cahe_candidates --out data/cache/candidate_replay
python -m pytest -q tests/test_cahe_candidates.py
```

输出 metrics 和 submissions，分别对应 results/metrics/cahe_candidates 和 results/submissions/cahe_candidates。daily.csv 只存所有基线和各方法有改动的整日，无改动日期取同折基线。参考诊断固定在 metrics 下的 reference 子目录，正常复跑不需要联网。若另有上述固定版本的本地 Roge 根目录及已核验的 Lebmar Round80，可独立再生三个参考表。

```powershell
python -m experiments.cahe_reference_audit D:/Roge D:/round80.csv data/cache/candidate_reference
```

先把上游 CRLF 统一为 LF 再核对两个得分文件。对照生成的 gaps.csv 与仓库版本 SHA256 后再使用。历史结果与所有候选保留原始来源，未更改 #37 的规则或结论。
