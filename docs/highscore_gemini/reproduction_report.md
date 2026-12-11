# 外部高分方案复现与防泄漏验证日志

## 1. 数据核验与实验协议

### 1.1 官方原始用户明细表核验
为支持 Route B2（渠道拆解）与 Route B3（用户分层），我们从 `96744769/The-Purchase-and-Redemption-Forecasts`（`S11`）提取了官方原始 `Purchase Redemption Data.zip` 中的 `user_balance_table.csv`（解压于仓库外临时路径 `/tmp/raw_tianchi/`，不入 Git 版本库），并与本仓库既有的 `results/eda/daily_activity.csv` 执行逐日对账：

- **数据规模**：2,840,421 行，28,041 名唯一用户，427 个交易日（2013-07-01 至 2014-08-31）。
- **总额一致性**：聚合 `total_purchase_amt` 与 `total_redeem_amt` 后，与 `results/eda/daily_activity.csv` 在全部 427 天上的最大绝对误差为 **0.0**。
- **渠道会计恒等式**：在全部 427 天上精确成立（最大绝对误差 **0.0**）：
  - $\text{total\_purchase\_amt} = \text{share\_amt} + \text{purchase\_bal\_amt} + \text{purchase\_bank\_amt}$
  - $\text{total\_redeem\_amt} = \text{consume\_amt} + \text{tftobal\_amt} + \text{tftocard\_amt} = \text{consume\_amt} + \text{transfer\_amt}$

### 1.2 统一 11 折严格因果回测协议
所有锚点基线、外部复现模型与 B1–B3 新模型均在同一套 11 折回测上评估（详见 `experiments/highscore_gemini.py`）：
- **4 个自然月折（`m4`）**：2014-05、2014-06、2014-07、2014-08（`cutoff` 分别为上月末，预测整月 30–31 天）。
- **7 个滚动 30 天周窗折（`w7`）**：起始日从 2014-06-21 每隔 7 天滚动至 2014-08-02（各预测未来 30 天）。
- **8 月末期留出折（`aug`）**：单独报告 2014-08 表现，用于观察临近 9 月时的状态匹配度。
- **评分口径（本地代理指标）**：采用官方分段悬崖公式，单日相对误差 $e_i = |\hat{y}_i - y_i|/y_i$ 在 $e_i \ge 0.3$ 时得 0 分，否则线性映射到 $[0, 10]$；按官方权重（申购 45%、赎回 55%）汇总为 200 分制综合分，同时记录申购/赎回分项分、MAPE、WAPE、均值偏差（Bias）与悬崖归零率（`bad_rate`，即 $e_i \ge 0.3$ 的天数占比）。

---

## 2. 外部方案复现清单与还原口径说明

严格区分「源码直接移植（`direct_port`）」与「依据论文/答辩总结重构（`inspired_reconstruction`）」：

| 模型代号 | 对应来源 | 复现类型 | 代码位置 | 关键实现细节与因果修正 |
|---|---|---|---|---|
| `b4_top4_stl_mult` | 2015 前四名答辩 PPT (`S12`) | `inspired_reconstruction` | `src/models/highscore_gemini/external_reproductions.py` | 以 2014-04-01 至 `cutoff` 为窗口：先 `STL(period=7, robust=True)` 提取周因子 $S_{\text{week}}$；将 31 天月份对齐到 30 天后 `STL(period=30, robust=True)` 提取月因子 $S_{\text{month}}$；在残差上用节假日/调休虚拟变量估计 $f_{\text{feast}}$，剔除节假日冲击后重做 STL，末 21 天中位数趋势外推 $f_1$，乘法重构 $\hat{y} = f_1 \cdot S_{\text{week}} \cdot S_{\text{month}} \cdot f_{\text{feast}}$ |
| `b4_bruce_median_pf` | `BruceQD` (`S09`) / `AndyWDH` (`S10`) | `direct_port` | `external_reproductions.py` | 使用 2014-04-01 至 `cutoff` 数据，按自然周归一化 $y_t / \bar{y}_{\text{week}}$，取各星期中位数作为周周期因子，乘以近 28 天去季节基线与日期中位数微调 |
| `b4_peizhe_log_hw` | `peizhe/Pur_Red_forecast` `PRF5.r` (`S04`) | `direct_port` | `external_reproductions.py` | 原 R 代码采用对数空间 Holt-Winters (`freq=7`)；Python 版使用 `statsmodels` `ExponentialSmoothing(trend="add", seasonal="add", seasonal_periods=7)` 在 $\log(y)$ 空间拟合，并叠加因果节假日乘子 |
| `b4_peizhe_arimax` | `peizhe` `example code for ODPS.R` (`S04`) | `direct_port` | `external_reproductions.py` | 对应原 R `auto.arima(..., xreg=...)`，在 Python 中采用 `SARIMAX` 配合星期、节假日、调休外生变量进行 30 步动态预测 |
| `b4_roge_eb_causal` | `Roge-hyj` `phase3_statistical_baseline` (`S07`) | `direct_port` (仅取严格因果部分) | `external_reproductions.py` | 严格只复现 Phase 3 统计校准（近端 `lag30/35` + `roll7/28` 基准 × EB 平滑 `strength=6` 的 `dow`/`day` 中位数比率），**完全剥离**仓库中依赖 9 月线上探测的 `v31..v107` 手工日期系数 |
| `b4_kfeng_stl_lm` | `kfeng123/romantic` `ROCK.R` (`S08`) | `direct_port` | `external_reproductions.py` | 从 2014-03-01 至 `cutoff` 做 `STL(period=7, robust=True)`，对去季节项拟合节假日/调休/月初月末 OLS，再加回周季节项 |
| `b4_chuanyu_periodic_mean` / `median` | `ChuanyuXue` `03.时间序列规则.ipynb` (`S06`) | `direct_port` | `external_reproductions.py` | 去偏乘法周期因子（先算 `weekday` 因子并去偏，再算 `day-of-month` 因子，按 `mean` 或 `median` 聚合） |

---

## 3. B1–B3 自主扩展与业务机制实现

| 路线 | 模型代号 | 代码位置 | 核心机制 |
|---|---|---|---|
| **Route B1** | `b1_cp_huber_both_whc` | `experiments/highscore_gemini.py` | 将 PR #31 验证有效的 CP-Huber（`epsilon=1.35, alpha=1.0`）同步扩展到赎回端并叠加 WHC 节假日校准 |
| **Route B1** | `b1_robust_rates_cp_huber` / `payday` | `src/models/highscore_gemini/event_and_calibration.py` | 在 2014-04-01 至 `cutoff` 内先以 MAD 规则清洗异常日后再估计周期率，并测试发薪日（1/10/15/25 日）与周末重叠交互项 |
| **Route B1** | `b1_eb_event_cal` | `event_and_calibration.py` | 针对小长假前一天、小长假首日、调休工作日、国庆前等稀缺事件，在 `<= cutoff` 历史残差上做经验贝叶斯收缩校准 |
| **Route B1** | `b1_asymmetric_cliff_shrink` | `event_and_calibration.py` | 利用 `<= cutoff` 内的回测残差，分别对工作日与周末在 $[0.90, 1.05]$ 网格上最大化官方 0.3 悬崖评分并施加向 1.0 的保守收缩，修正高估引发的悬崖归零风险 |
| **Route B2** | `b2_consume_transfer_huber` | `src/models/highscore_gemini/channel_and_cohort.py` | 按原始明细表将赎回拆为 `consume_amt` 与 `transfer_amt` 两条独立序列，各自拟合 CP-Huber 后相加再做 WHC 校准 |
| **Route B2** | `b2_six_channel_huber` | `channel_and_cohort.py` | 完整 6 渠道会计拆解：申购拆为 `share_amt`（基于 `<= cutoff` 末日余额与历史日收益率前向递推）+ `purchase_bal_amt` + `purchase_bank_amt`；赎回拆为 `consume_amt` + `tftobal_amt` + `tftocard_amt` |
| **Route B3** | `b3_big_small_50k_huber` | `channel_and_cohort.py` | 严格依据 `<= cutoff` 的用户历史最大单日赎回额是否 $\ge 5,000,000$ 分（5 万元）划分大户与小户，分群聚合后各自拟合 CP-Huber + WHC 并加总 |
| **Route B3** | `b3_freq_cohorts_huber` | `channel_and_cohort.py` | 严格依据 `cutoff` 前 60 天内用户的活跃交易频次划分低/中/高频三群，分群预测后加总 |
| **Route B3** | `b3_per_capita_huber` | `channel_and_cohort.py` | 将资金流分解为活跃用户数 $N_t$ 与人均金额 $A_t$ 分别预测后相乘（用于检验人口外推假设） |

---

## 4. 工程可复现性与零泄漏验证记录

1. **端到端运行**：执行 `python3 -m experiments.highscore_gemini --raw-dir /tmp/raw_tianchi`，全量跑完 20 个单模型 + 27 个 `CAHE-CP-Huber` 融合消融实验（共 11 折）并生成 5 份 2014-09 候选提交文件，总耗时 **35.17 秒**。输出完整留存于 `results/metrics/highscore_gemini/` 与 `results/submissions/highscore_gemini/`。
2. **未来标签扰动零泄漏测试**：`tests/test_highscore_gemini.py` 对 B1、B2、B3、B4 全部模型执行严格因果检查——将 `report_date > cutoff` 的所有真实标签乘以 `17.3` 并加 `9.9e9` 后重新预测，断言预测值与未扰动数据在 `atol=1e-9` 内完全一致。
3. **测试套件全量通过**：运行 `MPLBACKEND=Agg python3 -m pytest -q tests/test_highscore_gemini.py tests/test_cahe_purchase_huber.py tests/test_cahe.py`，**31 项测试全部通过**（零失败、零回归），同时校验了 5 份 9 月提交 CSV 的行数（30 行）、日期格式（`20140901..20140930`）、无表头、非负有限值以及冻结目标列与 158.6410 基线的逐日零偏差。
