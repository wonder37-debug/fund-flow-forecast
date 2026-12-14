# 潮汐 TidalFlow · CAHE v6 Ensemble 冻结与复现记录

[独立重训 CSV](../results/submissions/tidalflow/TidalFlow_CAHE_v6_201409.csv) ｜ [逐日对比](../results/metrics/tidalflow/comparison/differences.csv) ｜ [时间审计](../results/metrics/tidalflow/audit.json) ｜ [训练日志](../results/metrics/tidalflow/training/training.jsonl) ｜ [实验汇总](../results/metrics/tidalflow/summary.csv)

沿用 [#36 的 v6](https://github.com/wonder37-debug/fund-flow-forecast/commit/f2babb11819ba3ac42c4bd9bd450911a2992cb0f) 和 [#40 的 CPU 重训框架](https://github.com/wonder37-debug/fund-flow-forecast/commit/5e483d0ac25e15bc6673370811971661425afa05)。模型、特征、融合与校准参数冻结。只对历史折做诊断，不根据诊断选择版本。

|文件|SHA256|线上成绩|
|---|---|---|
|[#36 原件](../results/submissions/cahe_expert_causal/cahe_causal_v6_no_ridge_peak_ens_calR.csv)|`6492258d70eb4e36830e399ab7254a08308b30a52cfd4dc6a11f0d47291a8713`|用户报告实测 167.1959|
|TidalFlow_CAHE_v6_201409.csv|`2879a95cc9e97e39367a2401b69fdcdb36fe9a7949ba1a3aad1accfcaa9fad94`|未评测|

## 运行

在仓库根目录用 Python 3.13.5 执行。以下为 PowerShell 命令，输出目录需为新目录。安装清单沿用 #40 的文件名。只需在本地放置比赛原始 `user_balance_table.csv`、`mfd_day_share_interest.csv` 和 `mfd_bank_shibor.csv`。用户级数据不随分支公开。[运行环境、输入指纹和配置](../results/metrics/tidalflow/training/run.json)给出本次实际版本。

```powershell
python -m pip install -r requirements-v3.txt
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python -m experiments.tidalflow --raw "Purchase Redemption Data" --out run_v6
Get-FileHash run_v6/TidalFlow_CAHE_v6_201409.csv -Algorithm SHA256
```

[生成入口](../experiments/tidalflow.py)先在新目录逐窗训练，随后只读取刚生成的分量与原始历史。可以仅保留 src、experiments、configs 和依赖清单执行这一步。没有下载、旧预测、旧权重、成绩台账或样例金额输入。30 行按日期升序，无表头，金额以分为单位，最后统一用 np.rint 取整。模型权重在内存中重建，无需保存或加载 checkpoint。

以下命令在完整仓库中于生成后执行。独立的[验证程序](../experiments/verify_tidalflow.py)才读取旧版数据，核对发布指纹、分量、日级结果和差异来源。跨平台或依赖版本变化可能导致浮点差异，严格比对会报出首个不一致文件。

```powershell
python -m experiments.verify_tidalflow --check-run run_v6 --check-raw "Purchase Redemption Data" --write-comparison compare_v6
python -m pytest -q -rs
```

## 七个模型与时间边界

- [按日聚合](../src/data/v3_history.py)先按截止日截断流水，再算用户首现、活跃数、金额、余额。收益与 Shibor 按日连接，仅向前填充，首值缺失补零。按比赛日表日期视为当日结束时可见，原数据未提供日内发布时间或修订版本。9 月起报使用 2013-07-01 至 2014-08-31 共 427 日。四个历史起点分别有 304、335、365、396 日。
- [申购](../experiments/tidalflow_train.py)使用 CP-Huber 的 24 个原始特征加工作日 10/15 日合并指标，4 月起拟合，两个 Ridge 系数均为零。IRLS 使用 1.4826 × MAD 和 1.345 阈值系数。五折均收敛。iTransformer 与 MLP 按 56 天归一化，分别用 28、56 天历史，预测相对星期锚点的对数残差。日历与周期率逐个起点生成，真实输入截到起点前一日。仅训练完整 30 天标签已揭晓的窗口，9 月有 214 个窗口，每个网络分别用 42、1024、2024、77、314 五个种子，AdamW 训练 80 步，batch 32。普通日按 90% / 5% / 5% 融合。假日、调休上班日、假日前后三天只用 CP-Huber。
- [赎回](../src/models/v3_redemption.py)的 CatBoost、LightGBM 从 3 月起训练，分别为 150、80 轮。NLinear、MiniSOFTS 从 1 月起构造 28 天输入和 30 天标签，分别为 150、120 个 epoch。四者种子 42，各占 25%。按同类假期和补班日的历史比例调整，再用 WHC 对周一到周五的假日按 25% 原预测与 75% 历史假日估计融合。NLinear 列存储 float32 的最短往返文本，精确回读用 `dtype={"nlinear": "float32"}, float_precision="round_trip"`。
- [峰值集成](../src/models/tidalflow.py)只接收过去月份已完成的 30 日赎回基座。history 使用 #36 的历史人工标注（6 月 17、25 日，7 月 24 日，8 月 27 日），对应月份结束后才可用。这些日期属于模型先验，未验证每一天的 IPO 因果归属。detected 每月在普通工作日找实际与当时预测比值最大且超过 1 的日期。两路分别以各月最后峰值的星期众数和月内倒数周次中位数外推，取交集。旧版固定 IPO 列表显式传空，未调用人工修正函数。真实数据下两路都推出 9 月 24 日。合成测试改变历史后推算日期随之改变，清空标注则不再触发。
- 幅度沿用 [#36](../src/models/cahe_expert_causal.py) 的 peak_direct 和 peak_detected_balanced。前者对各月平均对数残差取中位数，指数还原后按 n/(n+1) 收缩到 1。后者沿用冻结算法内置的 9 个同星期窗口 × 3 个统计量，按成熟历史折绝对对数损失，在各组既定 20 档收缩和 10 档上限中取并列中位票，再取组间中位数。没有增加搜索或使用 9 月成绩选参。两路倍率等权，限制在 [1, 1.5]。
- 日历仅含预先公开的安排，见 [2013 年通知](https://www.sport.gov.cn/bgt/n4962/c649722/content.html)和 [2013 年 12 月发布的 2014 年通知](https://www.sport.gov.cn/bgt/n4961/c644255/content.html)。未引入预测月公告。日历校准使用最近 20 个普通工作日和 8 个普通周末日的中位数。历史样本的参照只取该样本月之前，位置截到 [0, 1.5]，权重 n/(n+3)。工作日假期末日和周日补班分别限制在 ±8%、±10%，跳过峰值已调整日。9 月 8 日、28 日分别调整 +8%、−8.9470%。
- [审计明细](../results/metrics/tidalflow/audit.json)保留各折最后观测日、历史预测末日、两路输入与目标、倍率、日历样本和实际动作。训练用各自截断的原始表。校准复用 8 月底的日表并在每折截断，四折共 16 个字段逐值通过独立聚合核对。已知历史表现和线上成绩参与了此前的方案选择，回测仅作回顾性验证。

## 差异归因

[完整对比](../results/metrics/tidalflow/comparison/comparison.json)按新值减原值计算，分母取原件金额。日级分解在取整前进行，合计与整数差最多相差 1 分。

|目标|不同天数|平均绝对差（分）|最大绝对差（分）|最大相对差|全月净差（分）|
|---|---:|---:|---:|---:|---:|
|申购|18|74,992.37|411,286（9 月 22 日）|0.126221%|−232,539|
|赎回|30|110,542.43|384,147（9 月 12 日）|0.148911%|+231,083|

原件使用归档神经输出和已发布的 TNE + WHC 基座。本次按 #40 重新在 CPU 训练。事后以本次 CP 配合旧神经分量核算可解释全部 30 个原件申购值，12 个保护日完全一致，18 个普通日差异均来自双神经分量。原 CUDA 与本次 CPU 的随机过程和数值实现有别，未单独测量各因素占比。

赎回基座 30 天都有偏差，旧基座缺少本次同环境的逐成员对照，无法唯一归因到某个成员。9 月 24 日直接倍率由 1.320802 变为 1.321759，另一支均为 1.45，等权后从 1.385401 变为 1.385879。基座变化贡献 −6,607.12 分，倍率变化贡献 +137,562.30 分，最终 398,380,006 → 398,510,961 分。9 月 28 日的日历倍率也随基座重算。相对差异不能换算为线上成绩。

## 历史验证

[逐日数据](../results/metrics/tidalflow/daily.csv) ｜ [逐折结果](../results/metrics/tidalflow/folds.csv) ｜ [消融和敏感性](../results/metrics/tidalflow/summary.csv)

沿用 #40 月初起报的固定 30 日窗口，5、7、8 月不评第 31 日，实际已发生的月末数据仍进入下一折训练。#36 的自然月归档与本次窗口、基座均不同，分数不可相减解释收益。单目标每日相对误差 e ≤ 0.30 时计 10 × exp(−e/0.25)，否则为零。按申购 45%、赎回 55% 合计。加权 WAPE 先分目标计算再加权，按折等权汇总。

|起报月|离线代理分|加权 WAPE|误差超过 30% 的单元格|
|---|---:|---:|---:|
|5 月|156.5474|21.4825%|8|
|6 月|141.3302|21.3906%|19|
|7 月|142.4901|19.9718%|13|
|8 月|170.3835|15.1993%|8|
|均值（单元格为合计）|152.6878|19.5110%|48|

冻结方案加 12 个消融、7 个单参数扰动，共 80 个折结果、2,400 行日级记录。除取消发薪指标需要另拟合 4 次 CP 外，均复用本轮分量。移除当前折模块时保留过去已发出的基座。关闭单个申购网络时，另一个网络承接 10% 权重。

- 相对冻结方案，OLS 替换 Huber 下降 4.0396 分，去掉发薪指标下降 0.3484，去掉双网络下降 1.1384，去掉 WHC 下降 2.1838。去掉保护规则反而提高 0.5278，去掉 MLP 提高 0.0709。
- 两路一致仅在 7 月 30 日触发历史校准，赎回相对误差从 42.82% 增至 110.53%，两者均为零分。关闭峰值后代理分不变，加权 WAPE 从 19.5110% 降到 19.2290%。8 月两路预测 28 日与 27 日，未触发。仅用 detected 的均分高 1.2678，增益全部来自 8 月。原方案未因这项结果改变。
- 神经总权重从 10% 改为 5% 或 15%，均分分别变化 −0.6056、+0.5935。峰值收缩 k 改为 0、2 或上限改为 1.40，分数不变但 WAPE 变化。日历收缩 k 改为 1 或 5，均分变化 +0.0010、−0.0005。有效事件很少，不能据此认定参数稳定。

## 执行核对

两次独立 CPU 训练均在无 results 和旧权重的目录完成，每次有 50 次申购网络训练、20 次赎回成员训练、5 次主 CP 及 4 次发薪消融 CP。日志记录训练步数、样本量、网络阶段损失、树模型训练 MAE 和 CP 的秩与收敛状态。CatBoost 在对数残差空间计 MAE，LightGBM 在金额空间计 MAE。首次调试时日志的 NumPy 秩值序列化失败，修复后重跑，5 月分量字节相同。统一输出精度与换行后用两轮各自的分量重新执行后处理，五个面板、训练日志、审计、逐日、逐折、汇总及 CSV 共 11 个文件逐字节一致。

本地专项测试 42 项通过。全量 pytest 在 CPU 环境 447 通过、1 项 CUDA 测试跳过、74 条警告。跳过的 `tests/test_final_deep.py::test_future_observations_cannot_change_issued_inputs_or_mature_labels` 已使用 RTX 4070 Laptop GPU 和 torch 2.8.0+cu128 单独通过。另已按原始样例核对日期、列数、非负整数和顺序。
