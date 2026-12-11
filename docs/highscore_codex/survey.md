# 天池资金流入流出预测外部方案调研

最有价值的新资料是三只熊冠军答辩的双周期 STL、月水平预测和消费／转出分解。lemondy 提供了异常诊断与特征选择的高分线索，peizhe 的仓库提供了日历回归和时序模型的可读示例。[资料索引](sources.csv) · [实验报告](experiment_report.md)

## 分数与赛季

- 2015 黄金联赛第一赛季提供 3 万用户样本且切换过数据，第二赛季在 ODPS 上使用 10 万用户且阶段中途换样。2016 年起的挑战 Baseline 长期开放第一赛季评测。各组即便都预测 2014 年 9 月，也没有证据表明评测样本相同。[第二赛季通知转载](https://www.10100.com/article/33435673) · [高校镜像](https://www.suibe.edu.cn/sdblab/2018/0616/c7047a60071/page.htm) · [官方当前赛题](https://tianchi.aliyun.com/competition/entrance/231573/introduction)
- 2015-07-25 的答辩转载榜单截图显示三只熊 229.44、天戲 229.30、酸辣紫菜泡面 224.62、kabujinuo 222.45。官方历史榜核对了队伍、顺序和提交日期，具体积分来自转载图。同期报道另核对了三只熊的答辩冠军身份。[官方历史榜](https://tianchi.aliyun.com/competition/entrance/3/rankingList) · [答辩及榜单截图](https://www.cnblogs.com/zhizhan/p/4868411.html) · [同期答辩报道](https://m.linkshop.com/article/news/331931)
- 同期 Xie 等论文提到按日相对误差做非线性积分，申购和赎回加权，9 月真实金额未公开。项目使用指数积分和 30% 截断作代理。本地差值无法换算为线上分数。[论文 §2.2、§10.1](https://archive.ymsc.tsinghua.edu.cn/pacm_download/21/183-2015A_Study_on_Prediction_Algorithms_for_Yu_EBao_Capital_Flow.pdf#page=5)

## lemondy

作者 2016-10-15 发布的参赛笔记记载，星期加节假日的线性回归约 185 分，2015-07-05 的 ODPS R ARIMA 加外生变量尝试约提高 0.3 分，2015-07-07 通过调整回归变量并剔除异常得到约 192 分。内嵌截图显示当天成绩 **192.232106**、当日排名 33，页面最佳排名 50。日期落在第二赛季换样后的窗口；当前没有可独立核对的账号明细和数据指纹。[原文](https://lemondy.github.io/2016/10/15/Ali%E5%A4%A9%E6%B1%A0%E5%A4%A7%E6%95%B0%E6%8D%AE%E7%AB%9E%E8%B5%9B/) · [作者截图](https://lemondy.github.io/images/record.png)

星期和星期加节假日可以按公开原理重算。最终窗口、变量、阈值和删除日期未披露；MAD 2.5、Studentized Residual、Cook’s Distance、高杠杆诊断、Tukey、Ridge 及前向特征选择是本轮的独立检验。异常标记仅代表模型诊断，保留样本与日历类型以区分业务结构和孤立大残差。

## 三只熊

读取了转载页内嵌冠军幻灯片。方法先按 427 个自然日汇总，预测总申购、消费和转出，后两者相加得到赎回。以每个用户历史最大单次赎回 5,000,000 分划分大额用户并做人均归一。月水平用 auto.arima，示例给出 ARIMA(0,1,0)，并利用线上评分修正。先做 7 日 STL，再在 2014 年 4–8 月做 30 日分解，用清明、端午等假期残差修正再估计季节项。中秋、国庆长假前、促销等另有调整思路。[冠军幻灯片](https://www.cnblogs.com/zhizhan/p/4868411.html)

| 公开环节 | 本地重构 |
| --- | --- |
| 月度水平与两个季节项 | log 尺度两阶段稳健 STL；无漂移 ARIMA(0,1,0) 一步预测用上月去季节日均；另比最近 28 日稳健水平 |
| 假期调整 | 从各 cutoff 已发生假期的 STL 残差学习倍率，按样本量收缩，重估去假期的序列。月项从 4 月起拟合，少于两个周期时仅使用周项 |
| 消费与转出 | 分别建模，在逐日核对原始分项与总额一致后相加 |
| 人均与大额分群 | 按 cutoff 内的最大单次赎回分类，以累计主动交易人数定义分母，仅根据最近 28 日外推未来人数 |
| 人工特日与反馈调参 | 缺少同样的赛时反馈、窗口和完整参数。保留通用日历修正，成绩只用本地代理评估 |

分群在每个 cutoff 重新建立。以当折用户快照回溯归类早期训练行用于预测下一月，历史分组不能解释为训练行当天实时可知。

## peizhe

核对主仓的 Python、R、SQL、README 和 2015 年 6–7 月提交。主仓只有 master，HEAD 为 4b990f23ef562691f79429901d0e5eface2c6eb6。17 个公开 fork 的更新时间均为 2015-07-04，README 指向的 chibaofang fork 已返回 404。公开历史树未找到 README 所列成绩 Word、关键数据 Excel 或决赛提交文件。[提交历史](https://github.com/peizhe/Pur_Red_forecast/commits/master/) · [fork](https://github.com/peizhe/Pur_Red_forecast/forks)

- PRF1/2 统计用户记录频次，PRF3 统计日交易和用户人数，PRF4 截取 4 月以来数据，PRF6 筛选活跃用户及余额范围，PRF7/8 汇总日总额与分项。PRF4 的计数变量名和 PRF8 中的硬编码单日也显示这是过程代码。
- PRF5.r 对 log 申购设周期 7，调用 HoltWinters 并预测 35 步。本地沿用 log 和周周期，用 statsmodels 对齐各折预测日期。
- ODPS R 示例使用 frequency=7、d=2、两个未公开的外生列。SQL 另提供日聚合、4 月以来样本和星期指示变量。本地运行限制搜索阶数的 d=2 周期 ARIMAX，以及低阶 ARIMA、日历 ARIMAX、季节 SARIMAX、两阶段 OLS/Huber 加 MA 或 ARMA 误差、HW 与回归残差和 HW 与 ARIMAX 融合。
- README 记录了决赛中的月初月末、节假日、调休和少数日期替换。局部替换公式、完整特征、混合权重和高分版本未披露，所有融合权重及日历变量在本项目独立声明。

[R 时序](https://github.com/peizhe/Pur_Red_forecast/blob/4b990f23ef562691f79429901d0e5eface2c6eb6/PRF5.r) · [ODPS R](https://github.com/peizhe/Pur_Red_forecast/blob/4b990f23ef562691f79429901d0e5eface2c6eb6/example%20code%20for%20ODPS.R) · [ODPS SQL](https://github.com/peizhe/Pur_Red_forecast/blob/4b990f23ef562691f79429901d0e5eface2c6eb6/example%20code%20for%20ODPS.sql)

## 补充资料

- Xie、Pan、Zhang 的同期论文以 3 万用户为背景，使用 2014 年 3 月后的较稳定阶段。9 月分数表报告 ARIMA 86.32、日历 OLS 110.94、手工特征 GBDT 115.01、GBDT/NN 70/30 融合 117.25。本地移植第 6 节 ARIMA(9,1,6)/(10,1,10)，以及特征组 1245 的 OLS 和独立 GBDT。具体编码和树参数存在实现差异，论文 NN 未训练。[论文 §6、§8–10](https://archive.ymsc.tsinghua.edu.cn/pacm_download/21/183-2015A_Study_on_Prediction_Algorithms_for_Yu_EBao_Capital_Flow.pdf#page=20)
- wangfin 是 2019 年学习项目。源码用 AR 或 Prophet 预测总申购、消费和转出，README 还提出直接申购与收益拆分及利率预测。本轮重跑固定 AR 阶数组合与用稳健日历估计的分项迁移，Prophet 手调版本未执行，作者未提供可比较的线上分。[固定源码](https://github.com/wangfin/Financial_forecast/tree/50d451c06d0df6df60f773e9523ac25fee11f279)
- ChuanyuXue 的 README 声称 143.5，Notebook 给出回归和日历特征。本项目已构建因果 CP，本轮复用 24/19 列做匹配 OLS、稳健回归和异常诊断。外部课程代码仅供学习，本分支用既有实现。[固定源码](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline/tree/7842700e4c4bcac7bb957009589df192275583db) · [项目 CP 原复现](../chuanyu_reconstructed_experiments.md)
- CatFoodDM 的课程项目记录 1 万元交易切分、STL、线性回归和 ARIMA。源码为 GPL-3.0。独立重构交易金额分解，与三只熊按用户最大赎回切分形成对照。[作者说明](https://cafodm.wordpress.com/2018/01/21/%E4%BD%99%E9%A2%9D%E5%AE%9D%E8%B5%84%E9%87%91%E6%B5%81%E5%85%A5%E6%B5%81%E5%87%BA%E9%A2%84%E6%B5%8B/) · [固定源码](https://github.com/CatFoodDM/Yu-E-Bao-CapitalForecast/tree/0bf5e271d9a464eb6f434d88c8b711f395c6d8cb)
- 检索覆盖 GitHub、Gitee、天池、博客园、CSDN、知乎、阿里云开发者社区、微信转载和中英文论文或报告。曾冠奇同期复盘、天池 ARIMA 实现和 2022 年中文时序论文作辅助对照。部分 Notebook 仅返回页面框架。未找到其余三队独立答辩原件、可读微信原始页或包含决赛预测的公开存档；失效入口也留在索引。[同期复盘](https://www.cnblogs.com/whu-zeng/p/4677277.html) · [中文论文](https://pdf.hanspub.org/FIN20220300000_28150252.pdf) · [天池社区](https://tianchi.aliyun.com/forum/post/78539)
