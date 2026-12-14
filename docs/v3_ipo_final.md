# v3 最终轮 · IPO 幅度和时点学习

## 结论与交付

**作业建议先验证 [course_issued_squared.csv](../results/submissions/v3_ipo/course_issued_squared.csv)**。它从三张原始比赛表重新训练全部成员。输入只有历史流水、收益、利率和普通业务日历。它从历史预测失误中学习哪天可能出现赎回峰值、需要调高多少。9 月预测日为 24 日，基座赎回约 287,550,980 分，最终 359,438,725 分。计算时使用未取整基座，最后统一取整。清空历史 IPO 标签后重算校准，全部 12 个起点的预测完全一致。它适合解释为赎回峰值预测，数据无法识别峰值的因果来源。

[原 v3-B](../results/submissions/cahe_expert_causal/cahe_causal_v3_payday1015_selective_ridge_ipo.csv) 的 **161.0844** 来自用户实际提交。SHA256 为 `387cd290d5f87c6541d428fe87cfd6e04e927d0eab879383031b93aaf537bb72`。旧预测未修改。对照程序重新选择 α、拟合申购、调用归档神经输出和赎回基座，重新估计 IPO 乘数，验证与实提原件逐字节一致。之前另一分支的 [161.1203 事后组合](https://github.com/wonder37-debug/fund-flow-forecast/blob/1b2896ab81853c3a2dcda6495bb188fbc5055f8f/results/submissions/cahe_online_followup/rest_salary_calendar_no25.csv) 和 [140.4639 简化回归](https://github.com/wonder37-debug/fund-flow-forecast/blob/0617461958f459845fe4a38f1f91494d1f045e5e/results/submissions/cahe_learning/coursework_cp_hybrid_purchase.csv) 也是用户报告实测，仅作背景。本分支台账只登记本分支的可核实原件。以下候选尚无天池分数。

|验证目的|文件|9 月 24 日赎回（分）|说明|
|---|---|---:|---|
|作业首选|[course_issued_squared](../results/submissions/v3_ipo/course_issued_squared.csv)|359438725|对当时预测的日期优化，学出 1.25|
|检查重训差异|[course_history_v3](../results/submissions/v3_ipo/course_history_v3.csv)|353187048|用历史事件推算日期，保留 v3 原公式，最接近实测方案的对照之一|
|另一种纯流水模型|[course_issued_reliability](../results/submissions/v3_ipo/course_issued_reliability.csv)|349423731|估计历史峰值信号的可信程度，得到 1.2152|
|历史标签的温和调整|[course_history_balanced](../results/submissions/v3_ipo/course_history_balanced.csv)|345061176|按 27 组并列解中位数选 1.20|
|高波动探索|[course_detected_balanced](../results/submissions/v3_ipo/course_detected_balanced.csv)|416948921|用检测到的极大值训练，1.45，可能过高|
|只检验倍率下调|[frozen_given_balanced](../results/submissions/v3_ipo/frozen_given_balanced.csv)|345066899|其余 59 个值等于原 v3|
|只检验倍率上调|[frozen_given_squared](../results/submissions/v3_ipo/frozen_given_squared.csv)|358958028|其余 59 个值等于原 v3|

若仅有两次验证机会，优先提交前两份。两者仅 9 月 24 日赎回不同，可以分辨同一套重训模型下的两种倍率。若要专门检验原 161.0844 上的 IPO 效果，选最后两份。保留 [关闭峰值](../results/submissions/v3_ipo/course_history_off.csv) 用于消融。没有根据 9 月成绩倒算真值。算法设计和这次选型已知旧方案与其线上表现，不能声称全程盲测。

## 可以独立重训的部分

见[作业说明](v3_course.md)。从 `feat/cahe-expert-causal-upgrade` 的 39b3298 创建独立分支，保留原日历和 CP 特征。复用仓库课程发布版 648593b 的数据聚合及 TNE 代码，调整导入位置，不依赖本机私有归档。原深度模型增加可选 CPU 张量构建入口，原调用默认 CUDA 保持不变。

- 读入 user_balance_table、mfd_day_share_interest 和 mfd_bank_shibor，得到 2013-07-01 至 2014-08-31 共 427 天。交易按日期聚合金额、活跃用户、首次出现人数和余额，收益率及利率按日期合并后只向前填充。原始用户数据不进入仓库。
- 申购沿用 24 列 CP-Huber 日历回归，增加每月 10 或 15 日且为工作日的指示，只惩罚新增列。测试不加特征、无惩罚及 α 为 0.5、1.5、3.0。重训路径按已完成月折申购代理分选 α，冷启动用首项，最终为 0.5。普通日融合 90% 回归、5% iTransformer、5% MLP，假期、调休及假期邻近日期保留回归。
- 复用原架构 inverted_separate 和 mlp_long，每个起点每种架构训练 42、1024、2024、77、314 五个种子。只用已完整揭晓的 30 天序列，按 56 日归一化，分别输入 28、56 天历史，使用 Huber loss、AdamW、batch 32 和原 800 步余弦计划的前 80 步。
- 赎回完整保留 TNE。CatBoost 学习周期基座对数残差，LightGBM 直接预测金额，NLinear 与 MiniSOFTS 分别训练 150 和 120 轮。四者等权融合，再做同构假期、调休和工作日假期校准。每个起点重新拟合，未读取旧预测或旧权重。
- 每次独立运行有 12 个起点，共训练 120 个申购网络、48 个赎回成员和 60 次 CP 配置拟合。原始 CUDA 训练与 CPU 随机序列有差异，旧赎回文件也与重新训练的 TNE 存在偏差。按原倍率重训的 course_history_v3 相对 v3 有 18 个申购、30 个赎回金额不同，最大相对差异分别为 0.1262% 和 0.1489%。重训路径只保证在本次固定环境内验证过可重复性，不继承原分数。

## 日期信息和学习方法

原方案在代码中给定 6 月 17、25 日，7 月 24 日，8 月 27 日和 9 月 24 日。核查到的[九洲药业发行安排](https://epaper.stcn.com/paper/zqsb/page/1/2014-09/16/A017/20140916A017_pdf.pdf)发表于 9 月 16 日，列明 9 月 24 日申购。这份证据晚于 8 月 31 日，无法支持在起报时已知该日的假设。原方案日期仅在 given 条件实验中使用。其余路径只使用起报前的信息。历史峰值标签沿用 v3，未独立核实每个日期的事件归因。

- **history** 只用已结束月份的历史标签。每月取最后一个峰值，求星期众数和该星期在月内的倒数位置中位数，众数相同时取近期值。6 至 8 月最后峰值为周三、周四、周三，倒数位置为第一、第二、第一，因此外推 9 月最后一个周三。7、8 月实际外推分别为 7 月 30 日、8 月 28 日，均未命中原标签。早于 7 月无足够标签。
- **detected** 在每个完整月折的普通工作日中取实际赎回与当时预测比率最大的低估日。5 至 8 月检测出 5 月 28、6 月 25、7 月 21 和 8 月 27 日。同样推得 9 月最后一个周三。按历史极大值学习幅度会系统性偏高。
- **issued** 继续用 detected 做时点外推，训练幅度时重新构造每个过去起点当时能预测的日期。6 月 25 日、7 月 30 日、8 月 27 日对应真实金额与原预测之比约 2.059、0.700、1.429。7 月错报也计入损失。这条补充路线是发现日期误差后提出的，解释时需标明探索性质。

原倍率用历史事件实际赎回除以此前 4 个同星期非事件日的中位数，对比率取中位数，偏离 1 的部分乘以 0.40，最后限制到 [1, 1.30]。复算的 4 个比率为 1.621、1.521、1.114、1.758，最终倍率 1.228259。

本轮对 2、3、4、5、6、8、10、12、16 个星期，均值、中位数、几何均值，0.05 至 1.00 的 20 档收缩，1.05 至 1.80 的 16 档上限做 8,640 项全枚举，联合搜索另含关闭。每个起点只按此前已揭晓的月折事件选择，同月多个事件等分权重。没有历史信号可区分配置的冷启动窗口不参与网格比较。比较绝对对数误差、对数误差平方、相对误差以及 cliff 损失。并列时按收缩、上限、周数、统计量名称排序。balanced 在每种参照内对并列倍率取中位数，再跨组取中位数。直接校准使用各月实际与预测的平均对数比的中位数。可靠度校准用无截距最小二乘估计原信号的对数缩放，限于 [0,1]。

**参数没有唯一答案**。按 v3 标签调参时 6 月还没有历史信号，只有 7、8 月能区分配置。课程路径的绝对对数损失下 2,317 组并列，9 月倍率范围 1.0949 至 1.40。改为 issued 的平方对数损失，276 组并列，均给出 1.25。按排序为 3 周、中位数、0.40 收缩、1.25 上限。这组数由网格选择，研究者决定搜索范围、损失和结构。去掉 6、7、8 月之一的调参误差但保留截至 8 月底的历史信号，倍率分别变为 1.00、1.6601、1.20。样本不足以断言该幅度稳定。

## 滚动回测与消融

[预先记录的协议](v3_ipo_protocol.md) 包含 5 至 8 月月初 4 折、6 月 21 日至 8 月 2 日的 7 个周起点，全部预测 30 天。周折不参加调参。原作者脚本的 α 选择另按原自然月口径复跑，得出 0.5 和月均 150.521，和这里首 30 日的口径不同。冻结链沿用全四月选出的 α，申购融合也沿用已选定的历史架构，历史表现仅供对照。以下均为离线代理。日相对误差 e 不超过 30% 时给 10 × exp(−e / 0.25)，超过给零，申购和赎回权重 45% 与 55%，折算为 30 日分数。

|链路|方法|月均|周均|
|---|---|---:|---:|
|冻结，给定日期|关闭|153.210|150.130|
|冻结，给定日期|原 v3|153.328|150.483|
|冻结，给定日期|只学窗口|153.498|150.294|
|冻结，给定日期|只学收缩|153.312|150.188|
|冻结，给定日期|只学上限|153.344|150.207|
|冻结，给定日期|并列解集成|153.301|150.182|
|冻结，给定日期|直接学习事件误差|153.138|149.193|
|独立重训，给定日期诊断|原 v3|153.508|150.485|
|独立重训|关闭校准|152.946|150.132|
|独立重训|history 原倍率|152.134|149.692|
|独立重训|history 并列解集成|152.704|150.000|
|独立重训|detected 并列解集成|154.214|150.621|
|独立重训|issued 可靠度|153.498|150.211|
|独立重训|issued 平方对数误差|153.670|150.310|

1. 主选相对关闭校准的月度均分增加 0.724，周均增加 0.178。但加权 MAPE 从 19.52% 升至 19.91%，周折从 19.41% 升至 20.39%。7 月 30 日预测从 357,224,938 分放大到 607,282,394 分，实际仅 250,117,716 分，两者都越过零分阈值，代理分没有反映恶化。
2. 7 个周折 210 条预测只覆盖 72 个不同日期。同日平均分差后折算为 30 天，主选提高 0.518，去除最大正贡献日 8 月 27 日后变成 0。月折提升同样来自该日。不能据此宣称自动选参已经稳定超过原方案。
3. 固定 history 并列解集成，移除发薪特征、只移除 Ridge、移除申购神经融合、移除 WHC 的月均依次为 152.095、152.444、152.531、149.978，完整为 152.704。将外推日提前或推迟一天的月均为 153.461 和 152.668。没有按此结果硬改 9 月日期。
4. 既有模型架构、搜索空间和时点外推假设均有人工设计。选择主选主要因为能从原始数据独立复现，且在拟合中计入错报。保留更高风险和较温和的候选，最终线上得分须以用户实际提交为准。

## 复现和审计

在仓库根目录执行，输出目录需不存在。独立作业仅需前两条训练命令。完整实验后两步使用本分支的历史归档和对照。

```bash
python -m pip install -r requirements-v3.txt
python -m experiments.v3_course --raw "Purchase Redemption Data" --out data/cache/v3_course
python -m experiments.v3_study --training data/cache/v3_course/training --out data/cache/v3_study
python -m experiments.verify_v3_course --run data/cache/v3_course --out data/cache/v3_check
python -m experiments.v3_package data/cache/v3_source.zip
python -m pytest -q -rs
```

- [训练选参](../results/metrics/v3_ipo/course_parameters.csv)、[事件误差](../results/metrics/v3_ipo/course_events.csv)、[删月敏感性](../results/metrics/v3_ipo/course_sensitivity.csv)、[原版 α](../results/metrics/v3_ipo/original_alpha.csv)。同目录 frozen 文件可复核原模型对照。
- [逐日记录](../results/metrics/v3_ipo/daily.csv)、[逐折指标](../results/metrics/v3_ipo/folds.csv)、[分组汇总](../results/metrics/v3_ipo/summary.csv)、[周折去重](../results/metrics/v3_ipo/verification/weekly_check.csv)。共 121 种链路与方法组合、1,331 个回测记录。trigger 表示所提议的日期，倍率为 1 时未实际调整。历史事件命中数只描述日期重合。
- [提交清单](../results/metrics/v3_ipo/manifest.csv) 记录指纹与差异。55 行去重后为 20 个独立重训文件、9 个冻结对照变体和原件。given_reliability 在冻结链回到了原件。清单的 scored_control 表示字节相同，只有原件登记过实测。
- 在独立目录解压源码包，仅传三张原始表，12 份训练面板和 20 个提交与完整运行逐字节一致。[无事件标签重算](../results/metrics/v3_ipo/verification/training_check.csv) 覆盖 12 个起点。主选 SHA256 为 `c64cb4134106fb7bb3cacf109f52e2a3837cd9bfecc1958c30f321251ae58baf`。
