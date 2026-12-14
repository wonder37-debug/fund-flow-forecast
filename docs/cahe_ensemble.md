# CAHE Ensemble 复现说明

[最终课程提交](../results/submissions/cahe_ensemble/cahe_ensemble_201409.csv)的天池实测成绩为 **167.1820 分**（用户报告）。文件共 30 行，按日期升序，ASCII 编码、LF 换行，无表头。列序为 `YYYYMMDD,申购,赎回`，金额以分计，输出时统一用 `np.rint` 取整。

SHA-256 为 `2879a95cc9e97e39367a2401b69fdcdb36fe9a7949ba1a3aad1accfcaa9fad94`。重命名前后的文件逐字节一致。

## 运行与核验

在 Python 3.13.5 环境中，从仓库根目录运行。原始数据目录包含 `user_balance_table.csv`、`mfd_day_share_interest.csv` 和 `mfd_bank_shibor.csv`。以下 PowerShell 命令沿用已验证的 CPU 环境。输出目录应为新目录。

```powershell
python -m pip install -r requirements-cahe-ensemble.txt
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python -m experiments.cahe_ensemble --raw "Purchase Redemption Data" --out run_cahe
Get-FileHash run_cahe/cahe_ensemble_201409.csv -Algorithm SHA256
python -m experiments.verify_cahe_ensemble --check-run run_cahe --check-raw "Purchase Redemption Data"
python -m pytest -q -rs tests/test_cahe_ensemble.py
```

[训练入口](../experiments/train_cahe_ensemble.py)逐月拟合七个模型。[生成入口](../experiments/cahe_ensemble.py)使用本次训练产生的分量，完成融合、校准和历史验证。训练及预测只需原始数据、`src`、`experiments`、`configs` 和依赖清单，不读取旧预测、成绩台账或预训练权重。

[核验程序](../experiments/verify_cahe_ensemble.py)在完整仓库中单独执行，逐字节检查五份模型分量、训练日志、审计记录、三份回测表和最终 CSV，并核对各折历史聚合。只检查已交付文件时可运行 `python -m experiments.verify_cahe_ensemble`。不同平台或依赖版本可能产生浮点差异。

## 数据与时间边界

[数据处理](../src/data/cahe.py)先截断流水，再按日汇总金额、用户数、首次出现人数和余额。收益率与 Shibor 按日连接，仅向前填充，起始缺失补零。日表按日期视为当日结束时可见，原始数据没有日内发布时间或历史修订记录。

9 月预测使用 2013-07-01 至 2014-08-31 的 427 天历史。每个起点只使用此前完整揭晓的 30 天标签。节假日和调休采用[2013 年安排](https://www.sport.gov.cn/bgt/n4962/c649722/content.html)和[2013 年 12 月公布的 2014 年安排](https://www.sport.gov.cn/bgt/n4961/c644255/content.html)。[时间边界审计](../results/metrics/cahe_ensemble/audit.json)记录各折最后观测日、历史峰值、预测日期、倍率及日历样本。

## 申购

|模块|实现|
|---|---|
|[CP Features](../src/models/chuanyu_reconstructed.py)|P24 和 R19 包含星期、月内位置、节假日距离、周期率及交互项。周期率按起报日截断历史计算。|
|[工作日发薪特征](../src/models/cahe_expert_causal.py)（Workday Payday Indicator）|仅在每月 10 日或 15 日且当天为工作日时，`is_payday_10_15_work` 取 1。该指标只加入 CP-Huber 的回归设计及其对照。|
|[CP-Huber](../src/models/cahe_purchase_huber.py)|P24 加工作日发薪特征，共 25 列。从 2014-04-01 起拟合，IRLS 使用 1.4826 × MAD 和 1.345 阈值系数，不使用 Ridge。|
|[CP-iTransformer、CP-MLP](../src/models/cahe_neural.py)|两者使用 28 天和 56 天历史，共用 56 天归一化尺度，预测相对星期基准的对数残差。各用 42、1024、2024、77、314 五个种子，AdamW 训练 80 步，batch 32。|
|[申购融合](../src/models/cahe_ensemble.py)（`blend_purchase`）|普通日按 90%、5%、5% 融合 CP-Huber、CP-iTransformer 和 CP-MLP。假日、调休上班日及假期前后三天只使用 CP-Huber。|

## 赎回

[TNE 与 WHC](../src/models/cahe_tne.py)先生成赎回预测。[赎回校准](../src/models/cahe_ensemble.py)再按以下次序处理，避免同日重复调整。

1. **TNE** 将 CatBoost、LightGBM、NLinear、MiniSOFTS 各按 25% 融合。树模型从 3 月起训练，分别为 150、80 轮。神经模型从 1 月起使用 28 天输入、30 天标签，分别为 150、120 个 epoch。种子均为 42。同类假期与周日补班的历史调整权重为 55%。
2. **WHC** 对周一至周五的放假日取 25% TNE 和 75% 历史假日估计，历史水平使用 28 天窗口。
3. **峰值日期预测（Peak Date Prediction）** 分别使用过去完整月份的人工标注和普通工作日赎回低估峰值。后者取每月实际与预测比值最大且超过 1 的日期。两路各按月内最后峰值的星期众数和倒数周次中位数外推，只有日期一致才调整。历史标注为 6 月 17、25 日，7 月 24 日和 8 月 27 日，仅在对应月份结束后使用，不作 IPO 因果归因。两路均推算出 9 月 24 日。
4. **峰值倍率集成（Peak Multiplier Ensemble）** 对历史残差估计与同星期参照估计等权取平均，范围为 [1, 1.5]。前者取月均对数残差的中位数，指数还原后按 n/(n+1) 收缩。后者沿用 9 个窗口和 3 个统计量，每组根据过去已完成折的绝对对数损失，对既定的 20 档收缩和 10 档上限取并列解的中位数，再跨组取中位数。9 月两项倍率为 1.321759 和 1.450000，合并后为 1.385879。
5. **日历赎回校准（Calendar Redemption Calibration）** 使用最近 20 个普通工作日和 8 个普通周末日的中位数。历史事件参照只取该月之前，位置截到 [0, 1.5]，收缩权重为 n/(n+3)。假期最后一天恰逢周一至周五时，调整上限为 ±8%。周日补班上限为 ±10%。已做峰值调整的日期跳过。

## 配置和实验数据

[运行记录](../results/metrics/cahe_ensemble/training/run.json)保存输入 SHA-256、依赖、种子及模型配置。[训练日志](../results/metrics/cahe_ensemble/training/training.jsonl)保存步数、样本量、损失和 CP-Huber 收敛状态。五个起点的训练分量按 `YYYYMMDD.csv` 命名。NLinear 列按原始 float32 读取，复算 TNE 时使用 `dtype={"nlinear": "float32"}, float_precision="round_trip"`。

## 历史验证

[逐日数据](../results/metrics/cahe_ensemble/daily.csv) ｜ [逐折结果](../results/metrics/cahe_ensemble/folds.csv) ｜ [消融和敏感性](../results/metrics/cahe_ensemble/summary.csv)

每月 1 日起报，预测 30 日，5、7、8 月不评第 31 日，实际已发生的月末数据仍进入下一折训练。单目标每日相对误差 e ≤ 0.30 时计 10 × exp(−e/0.25)，否则为零。按申购 45%、赎回 55% 合计。加权 WAPE 先分目标计算再加权，按折等权汇总。

|起报月|离线代理分|加权 WAPE|误差超过 30% 的单元格|
|---|---:|---:|---:|
|5 月|156.5474|21.4825%|8|
|6 月|141.3302|21.3906%|19|
|7 月|142.4901|19.9718%|13|
|8 月|170.3835|15.1993%|8|
|均值（单元格为合计）|152.6878|19.5110%|48|

冻结方案加 12 个消融、7 个单参数扰动，共 80 个折结果、2,400 行日级记录。除取消发薪指标需要另拟合 4 次 CP 外，均复用本轮分量。移除当前折模块时保留过去已发出的基座。关闭单个申购网络时，另一个网络承接 10% 权重。

- 相对冻结方案，CP-OLS 替换 CP-Huber 下降 4.0396 分，去掉发薪指标下降 0.3484，去掉双网络下降 1.1384，去掉 WHC 下降 2.1838。去掉保护规则反而提高 0.5278，去掉 CP-MLP 提高 0.0709。
- 两路一致仅在 7 月 30 日触发历史校准，赎回相对误差从 42.82% 增至 110.53%，两者均为零分。关闭峰值后代理分不变，加权 WAPE 从 19.5110% 降到 19.2290%。8 月两路预测 28 日与 27 日，未触发。仅用残差检测 的均分高 1.2678，增益全部来自 8 月。原方案未因这项结果改变。
- 神经总权重从 10% 改为 5% 或 15%，均分分别变化 −0.6056、+0.5935。峰值收缩 k 改为 0、2 或上限改为 1.40，分数不变但 WAPE 变化。日历收缩 k 改为 1 或 5，均分变化 +0.0010、−0.0005。有效事件很少，不能据此认定参数稳定。
