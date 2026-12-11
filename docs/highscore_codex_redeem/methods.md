# 拟合与复现

## 独立渠道与结构识别

普通日训练量按消费、转支付宝余额、转银行卡拆开，核验三者逐日相加等于总赎回。每个渠道的响应为 log 金额，设计包含截距、6 个星期哑变量、按月长归一的月内相位正弦和余弦、月初及月末 3 天标志。节假日、调休、节前后、已知购物日进入保护区。以带 Ridge 的加权最小二乘起步。从初拟合残差取全局 MAD。工作日及周末各自的 MAD 按组内样本量和 12 个等价全局样本收缩。IRLS 用以下权重并固定尺度。

```text
u_i = (log(y_i) - x_i beta) / scale_i
Huber_weight_i = min(1, 1.345 / abs(u_i))
weight_i = recency_i * Huber_weight_i * (pooled_scale / scale_i)^2
```

时间权重为 42 日半衰期，消融分别固定等权、移除月内项、改为加权最小二乘及合并到总量拟合。系数回到金额空间逐渠道加总。普通日 50% 融合，其余日使用 TNE + WHC。保总量对照只用普通日预测和调整渠道预测汇总规模。变点扫描用普通日近 105 个观测，按同星期中位数去季节后比较两段中位数。候选断点按 7 个观测间隔遍历，每段至少 21 个观测；MAD 近似统计量至少 3.5，同时 log 幅度至少 0.07 才启用单一的收缩渠道截距。它是保守的结构诊断，扫描结果不解释为独立显著性检验。

## 原生成员、残差及边界

真实 V1 私有本地源代码由已有 `archive_run` 从原始四成员返回中提取，保留原训练起点、特征、seed、模型参数。CatBoost 仅在 log 残差改 delta=0.12 的原生 Huber。LightGBM 对中心化金额训练，恢复原量纲，使用 0.90 和 0.15 的 Huber delta。神经网络共用同种子和结构，在输入的 log 金额/协变量空间改为 SmoothL1 beta=0.12。所有改变先经过同一 V1 仿射校准，在四个成员中按实际 1/4 计算新旧净增量，再通过 WHC。同运行环境的原始架构作配对扣除。部署时把净增量加到归档的冻结基线，避免重新训练的数值误差覆盖已评分版本。

残差模型只使用预测起点早于已经观察的真实日期的样本，按有效窗口保留同一标签最早起报的预测。排除受保护日。估计 log(真实值/TNE+WHC)，对照使用相对残差 exp(log-ratio)-1。因子为截距、周末、月初、月末、预测 lead、四成员分歧。日期相关尺度采用上述部分汇聚的 MAD。Student-t 使用 4 自由度，迭代权重为 5/(4+u²)。所有候选以统一上限约束 log 调整，内部回放每个供体预测发出时可用的样本，最小 20 个训练与 14 个历史时间验证点。选择评分为历史 MAPE，并包含零调整。未来分歧由当折四成员预测得到。

## 节假日事件

用随项目归档的公开法定日历构造事件。日历读取延伸到 10 月 7 日，9 月 28 日调休及国庆前工作日可使用已知的 10 月公共日历。日期归属最近事件，每天至多一个事件，保存区分工作日／周末假期、首日／中段／末日、节前后工作日、调休及月末叠加。普通日水平从各期起报前的至多最近 42 个普通日，按星期中位数估计。每个历史事件的归一化水平一律在该事件首个受影响日之前冻结。只纳入事件末日已经成熟的供体。

对历史水平的 log-ratio 拟合无截距、带 Ridge 的 Huber。基本假期项与位置共同拟合，罕见的月末叠加和调休使用更强的惩罚。每个事件总权重相等。惩罚 6、12、24 用至少有两个更早供体的历史事件逐次留出，以日指数代理分选取。最终只把节前、节后渠道锚点与 V1+WHC 等权融合。完整角色、仅假期当天、假期周边含调休等路线分别回放和记录。事件级基线是普通日锚点，真正 TNE+WHC 的效用由 5–8 月配对折另测。

## 从本地存档复现

需可读取原始用户日表、已聚合的 427 天日表、V1 私有历史源代码与历史提交、Stage 5.2 成员保存文件。版本库归档分支还提供前两轮按日预测、官方日历和冻结基线。私有源及用户日数据留在本地。原始 `stage52_members_v2.csv` 来自 `experiments.stage52_members.collect`，曾保存与已评分文件有极小差异的回放结果。复现时优先使用 SHA256 与清单对应的文件。选择及试投候选文件名在配置中固定。

在本研究 worktree 下运行。示例为 PowerShell，令 `$sourceRepo` 指向持有这些文件的本地目录，`$run` 指向新的可写目录。使用同版本 CPU 环境生成稳定的数值结果。

```powershell
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'

python -m experiments.highscore_redeem_members `
  --archive "$sourceRepo/tianchi_fund_flow_archive" `
  --daily "$sourceRepo/data/processed/daily.parquet" `
  --output "$run/native_pairs.csv"

python -m experiments.highscore_codex_redeem `
  --daily "$sourceRepo/data/processed/daily.parquet" `
  --raw "$sourceRepo/Purchase Redemption Data/user_balance_table.csv" `
  --archive-members "$sourceRepo/data/cache/stage52_members_v2.csv" `
  --v1-scored "$sourceRepo/tianchi_fund_flow_archive/01_scored_submissions/v1_score_140.6838.csv" `
  --native-members "$run/native_pairs.csv" `
  --candidates configs/highscore_codex_redeem_candidates.json `
  --output "$run/metrics" --submissions "$run/submissions"

$env:MPLBACKEND = 'Agg'
python -m pytest -q
```

相同归档输入和成员预测重跑滚动后处理，两次生成的 15 份指标产物与 5 份提交 CSV 的 SHA256 全部匹配。环境、原生重训和滚动日志均随结果归档。不同平台的神经训练可能有微小数值差异。

[逐日成员预测与增量](../../results/metrics/highscore_codex_redeem/member_comparison.csv) · [指标、环境及日志](../../results/metrics/highscore_codex_redeem) · [候选](../../results/submissions/highscore_codex_redeem)
