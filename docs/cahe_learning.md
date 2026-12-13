# 资金流预测最终实验与作业复现

## 交付建议

作业优先验证 [coursework_cp_hybrid_purchase.csv](../results/submissions/cahe_learning/coursework_cp_hybrid_purchase.csv)。从每日流水训练两个日历回归模型，再用历史预测误差学习申购修正，保留原回归赎回。选它是因为能独立重训、每日修正可以追溯、周滚动检验较强。它的月度均分低于 CP 原模型 2.78 分。更看重简单和月度稳定性时，选 [coursework_cp_base.csv](../results/submissions/cahe_learning/coursework_cp_base.csv)。两者都没有 9 月手填金额、日期补丁、外部预测或线上分数输入。

**161.1203 仍是本仓库自主方案的用户报告最高实测**。[得分原件](../results/submissions/cahe_online_followup/rest_salary_calendar_no25.csv) 和 [台账](../results/submissions/online_submissions.json) 已核对，保留原 SHA256 `1cc77e857b919b3314fab78010d77f59a199cb43627139f4a3d6204c7768a2ca`。该方案利用过线上反馈。把旧周末、发薪日、假期末和调休日规则逐折重放，9 月 60 个值全部等于原件。下表的 replay.base 指这套方法在历史窗口的表现。**所有新候选均未提交天池，无法据此宣称超过 161.1203。**

|建议用途与文件|6–8 月均分|7 个周起点均分|月度加权 MAPE|相对对照的周折胜数|理由与风险|
|---|---:|---:|---:|---:|---|
|历史对照 replay.base|152.81|151.19|18.69%|—|事后组合，仅用于对照|
|作业主选 [CP 申购混合](../results/submissions/cahe_learning/coursework_cp_hybrid_purchase.csv)|149.82|155.46|18.49%|4/7|独立重训，7 月申购校准失效|
|作业对照 [CP 原回归](../results/submissions/cahe_learning/coursework_cp_base.csv)|152.60|152.43|18.23%|4/7|直接输出回归结果，解释最简单|
|作业对照 [CP 周末自动选参](../results/submissions/cahe_learning/coursework_cp_weekend.csv)|152.75|154.04|18.28%|4/7|只动 6 个金额，最大降幅触及搜索上限|
|竞赛 [CAHE 混合 LightGBM](../results/submissions/cahe_learning/cahe_hybrid_lgbm.csv)|152.37|150.24|18.82%|1/7|以 158.6410 路线为基础，两种窗口均好于其自身基座，沿用历史模型归档|
|竞赛 [对照上只学习申购](../results/submissions/cahe_learning/replay_hybrid_purchase.csv)|151.78|152.97|18.75%|4/7|保留 161.1203 的 30 个赎回值，月度均分降低|
|竞赛 [对照上双目标残差](../results/submissions/cahe_learning/replay_residual.csv)|153.16|147.20|19.10%|3/7|月度略升，周滚动反向，检验另一类假设|

有两次机会且以作业为先，建议对比 CP 申购混合与 CP 原回归，只有申购不同。第三次可以验证 CP 周末模型。竞赛候选中优先试 replay_hybrid_purchase。保留候选多样性，避免按单一代理分排序。若根据线上成绩再选文件，报告中应说明选型使用过反馈。

## 如何复现

在仓库根目录使用 Python 3.13.5。每次指定新的输出目录。只复现作业时运行以下命令。

```bash
python -m pip install -r requirements-cahe-learning.txt
python -m experiments.coursework_cp --raw "Purchase Redemption Data/user_balance_table.csv" --out data/cache/cp_homework
```

从文件读取 report_date、total_purchase_amt、total_redeem_amt，按天求和。原表 SHA256 为 `0ffa2b34e770786b2d0c571ea5007c08e4140003a640e94d9e595ef83d8da996`。省略 `--raw` 可使用仓库的 [427 天日汇总](../results/eda/daily_activity.csv)。2013-07-01 至 2014-08-31 两条路径的日金额完全相同。所有入口均按 20140901 至 20140930 输出日期、申购、赎回，单位分，整数，无表头。

CP 的 predictions.csv 含每个起点、目标日期、方法及两项预测。parameters.csv 记录每次内层选择，fits.csv 记录残差训练样本及拟合数。主选 SHA256 为 `e41f91bd27e2ff91c1ac19a61881dd11b404d1d79627e39b2c06e1635df2ac37`。

完整实验使用仓库中的历史归档和日汇总。前三个训练入口均可额外指定 `--raw`，第一个入口加 `--coursework` 可只训练 raw。以下命令需要全量实验仓库。

```bash
python -m experiments.cahe_learning --out data/cache/learn
python -m experiments.coursework_shape --weekly --out data/cache/shape
python -m experiments.coursework_cp --weekly --out data/cache/cp
python -m experiments.cahe_learning_report --main data/cache/learn --shape data/cache/shape --cp data/cache/cp --output data/cache/report
python -m pytest -q -rs
```

汇总命令在指定目录下生成 metrics/cahe_learning 和 submissions/cahe_learning。可用 `python -m experiments.coursework_hybrid --out data/cache/seasonal` 单独重训 raw.hybrid 并导出 9 月分模型预测。独立目录只放源码、日历、依赖，显式传原始交易表，未放入旧 CSV 或模型。CP 20 份、shape 5 份、raw 1 份与带周折的完整运行逐字节一致，包括 CP 两个方法的相同输出。没有上传原始流水。

## 数据边界与训练过程

[首轮协议](cahe_learning_protocol.md) 在训练前提交。预设 raw、cahe、replay 三条路径。发现 7 月偏差后增加 shape、cp 和固定总额分配实验，周末单独搜索与节假日参照混合也属于补充分析。这些历史月份已被多次分析，不能当作全新盲测。

- raw 的起点预测为过去 28 天每个星期几的中位数。额外使用 2013-11-02 起连续 6 个互不重叠的 30 天窗口预热。9 月有 300 个历史日误差和 9 个可调参的学习窗口。
- cahe 在 11 个历史起点重拟合 CP-Huber，使用同起点归档神经预测和 Stage 5.2 赎回分支，9 月核验并读入已归档 CAHE-CP-Huber。未重新训练旧神经网络。replay 再叠加原专家方案，仅用于竞赛探索。
- cp 用已有 [ChuanyuXue 周期特征重建](../src/models/chuanyu_reconstructed.py) 与 [Huber 回归](../src/models/cahe_purchase_huber.py)。从 2014-04-01 至起点前一天分别拟合 24 特征申购 Huber、19 特征赎回 OLS。输入包括星期、工作日、与假期的距离、历史周期比率等。申购用 OLS 初始化，按残差的 MAD 定尺度，迭代降低异常日的权重。保留既有特征工程设计。9 月用 153 天拟合基座，另有 120 条误差记录学习校准。无冻结的 9 月模型输入。
- 月度起点为 5、6、7、8 月 1 日，每次预测接下来 30 天，5 月作为冷启动诊断。周起点为 6 月 21 日至 8 月 2 日，每 7 天前移一次。周折只评估，不写回训练。特征仅用当时已知信息，训练标签只取起报前已观察的日期，内层调参只看已完整结束的历史预测窗口。例如 6 月 21 日 CP 只有 50 天已观察误差，规则可用 1 个完整验证月，残差模型还没有完整验证月。初次没有训练样本时保留基座，有训练样本但无验证时选每族首个配置与最小收缩比例。
- 各目标独立最小化历史窗口平均绝对对数误差加 0.25 倍跨窗标准差。可搜索范围、稳定性权重、模型族、特征和选择只校准申购都由研究者设计。各日期的金额与修正方向由训练和统一算法产生。发薪特征是假设，未观察到真实发薪记录，回测无法证明因果。

## 三种方法

1. **自动规则**。遍历普通周末、事件日、全部日期三种范围，2/3/4/6/8/10/12/16/20 个同星期样本，均值或中位数，只下调或双向，五档修正比例和六档上限，加上不修正，共 3,241 项。假期与调休的替代参照固定为最近 8 个普通周末日、20 个普通工作日的中位数。单独的 weekend 实验只比较 1,081 项。搜索使用历史预测，未用天池分数。
2. **直接学习误差**。目标为 log(真实金额 / 基座预测)。输入为预测步长、星期和月内周期、基座相对水平及近期趋势。比较 5 个 Ridge 正则系数，LightGBM 与 CatBoost 各 6 种深度、轮数及损失组合。树模型每项训练 37、83、149 三个随机种子。每个学习器再搜索 0.125、0.25、0.5、0.75、1 五档残差系数。
3. **混合模型**。在误差学习上添加假期、调休、发薪前移或顺延、月初月末等特征，以及同星期、同月内日期、工作和休息日水平相对预测的差距及交互项。按目标和模型族用内层窗口选参。三个模型的收缩后对数残差取均值，取指数乘以基座预测，最后按分取整。另测单模型、只动一个目标、三者同向才修正、允许归零的二次收缩和节日历史相对水平混合。

主选 9 月的申购用了 Ridge α=320、LightGBM 深度 2 共 40 轮 RMSE、CatBoost 深度 4 共 60 轮 MAE。对应系数为 0.125、0.5、0.5。三者都从 6、7、8 月内层预测选出。对 CP 原回归的 30 个申购值都有调整，最大绝对相对改动 5.69%，赎回完全相同。主选采用单目标是看过消融结果后的设计选择。

自动周末模型在 CP 上选择申购最近 16 个普通同星期样本的中位数，只下调，比例 100%，上限 20%。赎回为 8 个、中位数、只下调、50%、上限 5%。9 月实际影响 13、14、27 日申购及 14、20、21 日赎回，27 日申购触及 20% 边界。日期由统一条件触发。样本有限，6 月起报的申购参数还是 4 个、100%、上限 10%，并无证据表明某组数字是普适常数。

## 消融、失败和风险

下表为同窗口的 cliff 离线代理。相对误差 e 不超过 30% 时得 10 × exp(−e / 0.25)，超出记零。申购、赎回权重分别为 0.45 和 0.55，折算为 30 日分数。另报线性衰减分、加权 MAPE、超 30% 比例、分目标总量偏差。均不作为天池实测。

|路径与方法|6 月|7 月|8 月|月均|周均|
|---|---:|---:|---:|---:|---:|
|replay.base|141.91|143.57|172.94|152.81|151.19|
|cahe.base|140.68|143.92|170.62|151.74|149.46|
|raw.base|135.16|123.63|159.37|139.39|133.63|
|raw.hybrid|151.36|100.41|163.33|138.37|130.17|
|shape.shape|127.40|113.20|141.16|127.25|141.21|
|cp.base|138.58|156.78|162.44|152.60|152.43|
|cp.rules 全范围搜索|147.00|143.12|156.66|148.93|139.98|
|cp.weekend 限定普通周末|137.82|155.71|164.71|152.75|154.04|
|cp.residual 去掉两组业务输入|139.10|115.13|164.18|139.47|137.57|
|cp.calendar 只加日历|139.24|107.58|157.99|134.94|140.38|
|cp.donors 只加历史参照|137.30|108.13|166.32|137.25|141.07|
|cp.hybrid 双目标|141.17|106.71|161.88|136.59|146.76|
|cp.allocation_hybrid 固定总额|139.72|140.94|163.13|147.93|150.03|
|cp.hybrid_purchase 只学申购|139.10|144.72|165.64|149.82|155.46|

- 7 月 raw.hybrid 的赎回总量高估 33.05%。补充 shape 路线把历史分成 28 天完整块，去掉块内对数中位数，用 Ridge、ExtraTrees、CatBoost 学习日历形状，联合选择 84/168/364 天历史和 14/28/42/56/84 天水平窗口，取三族预测中位数。去掉业务日历后月均从 127.25 降到 119.68，但完整模型在 7 月仍高估赎回 33.08%。保留负结果。
- 6 月 cp.base 赎回低估 23.9%，7 月却高估 3.28%。双目标混合将 7 月的高估放大至 24.11%。固定 CP 总额、按混合预测比例分摊、余分给小数余数最大的日期后，7 月回到 3.28%。与直接保留 CP 赎回相比仍无稳定优势。允许完全不修正时，9 月 cp.stack、cahe.stack 和 replay.stack 两个目标均选零，分别回到各自基座。
- 七个周折共 210 条日预测，只有 72 个不同日期。先按目标日期平均相对 replay.base 的分差，再折算为 30 天，主选提高 4.33，去掉贡献最大的正增益日并保持分母不变后仍提高 2.74。月折仅赢 1/3，周折赢 4/7。不能将周折当作七次独立成功。
- 5 至 8 月每月前 30 天共 120 天，其中普通周末 31 天、假期 5 天、调休工作日 1 天。主选在假期的折算分从 CP 原回归的 116.64 升至 119.95，普通周末从 165.91 降至 163.39。调休样本只有 5 月冷启动那一天，无法判断 9 月调休的真实增益。

## 审计文件与验证

- [逐日预测](../results/metrics/cahe_learning/daily.csv)、[逐折指标](../results/metrics/cahe_learning/folds.csv)、[汇总与去重](../results/metrics/cahe_learning/comparison.csv)、[分场景指标](../results/metrics/cahe_learning/regimes.csv) 包含 70 个路径与方法组合，770 个窗口记录，23,100 条双目标日预测。分场景的发薪与季末标签允许重叠。
- [拟合次数](../results/metrics/cahe_learning/fits.csv)、[选参](../results/metrics/cahe_learning/choices.csv)、[CP 拟合](../results/metrics/cahe_learning/cp_fits.csv)、[CP 选参](../results/metrics/cahe_learning/cp_parameters.csv)、[形状模型选参](../results/metrics/cahe_learning/shape_parameters.csv)、[配置](../results/metrics/cahe_learning/run.json)。主实验 12,792 次、CP 补充 3,608 次残差拟合。shape 每起点两组特征各拟合 9 次 Ridge、18 次 ExtraTrees、18 次 CatBoost，18 个起点共 1,620 次。合计 18,020 次，包含多种子和重叠起点，不重复统计复跑、基座拟合、规则枚举或缩放。
- [预测清单](../results/metrics/cahe_learning/manifest.csv) 包含 SHA256 及相对 161.1203 的变化。63 个导出记录去重后 60 份文件。两份与已知 CAHE 和 replay 基座相同的记录不再导出，cp.stack 与 cp.base 合用文件。其余文件用于审计消融，优先验证本页开头的六份。
- 本地全套 pytest 通过 443 项，默认环境跳过一项 CUDA 依赖测试，另在 GPU 环境单独通过。测试覆盖日期与金额、未来标签隔离、完整验证窗口、规则枚举映射、CP 复拟合、总额守恒、归档逐折重算和文件指纹。
