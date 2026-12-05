# ChuanyuXue 线性回归方案复现与 11 折评测报告（真实线上 143.5028）

> **核心结论**：在 `feature/chuanyu-reconstructed` 分支上实现了 ChuanyuXue 公开特征线性回归方案的**严格按截止日防泄漏**版本，并生成 `results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv`，经 SHA256 与逐日数值核对，与用户实测得分 **`143.5028`**（**本阶段最高真实线上成绩**，超越 `Stage 5.2 Hybrid 141.0157` **`+2.4871` 分**）的原始文件 **100% 字节级完全一致**。
>
> **口径声明**：本报告严格区分四类口径——**成熟选型代理分**（`<= 2014-07-31` 的 3 月折 + 2 周折离线代理）、**完整 11 折统计结果**（4 月折均值、7 周滚动均值及 11 折 MAPE/Bias）、**8 月 Holdout 离线代理分**（`month_2014-08` / `weekly_2014-08-02`）与**真实线上成绩**（`143.5028` / `141.0157`）。

---

## 1. 字节级完全一致复现核验

- **生成文件**：`results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv`
- **SHA256 指纹**：`290b8060129fc008c6371bb2bbe3f76083fe0337d245bb475e6838c4c368803e`（与实测 `143.5028` 原文件 **完全一致**，30 天申购/赎回最大绝对误差均为 **`0.0`**）
- **原子写入保护**：`experiments/chuanyu_reconstructed.py` 的 CLI 传入官方指纹，重新生成预测文件时先写入同目录临时文件并校验 SHA256，仅当与官方基线指纹完全一致时才原子替换正式文件，直接调用生成函数时须传入 expected_sha256 才会执行指纹核验。
- **核心建模配置**：
  - 特征构造起点 `feature_start = 2014-03-31`，训练窗口 `2014-04-01 ~ cutoff`（9 月预测为 `2014-04-01 ~ 2014-08-31`，153 天），金额单位为原始表单位（分，`1e8 分 = 100 万元`）。
  - 模型：纯 `sklearn.linear_model.LinearRegression`（申购 24 维 `PF`、赎回 19 维 `RF`）。
  - 关键特征：
    - 距离特征：仅名称包含 `holi` 或 `month` 的距离列（`dis_from_holiday`、`dis_to_holiday`、`dis_from_holiendday`、`dis_to_holiendday`、`dis_from_startofmonth`）在 `> 5` 时截断为 `10`；`dis_from/to_work` 与 `dis_from/to_nowork` **不截断**（例如 `2014-05-09` 在 5 月 4 日调休补班及连续五个工作日之后，`dis_from_nowork = 6`）。
    - 显式调休周日标志（`is_work_on_sunday`）、特征交叉项（`dis_to_nowork * dis_from_purchase_peak`、`dis_from_redeem_valley * dis_from_redeem_peak`）以及按月滚动扩展计算的 `weekdayrate / dayrate`。
  - 防泄漏保证：`src/models/chuanyu_reconstructed.py` 在任意折构造特征前先强制抹除 `> cutoff` 的所有目标标签，已通过多截止日全局未来标签扰动不变性单测。

### 基线审计发现（为保持 143.5028 字节级一致，基线代码不改动，留待优化分支改进）
1. **节假日与调休一致性**：`HOLIDAY_SPANS_2014`（清明 04-05~07、五一 05-01~03、端午 05-31~06-02、中秋 09-06~08、国庆 10-01~07）与 `MAKEUP_WORKDAYS_2014`（`2014-05-04`、`2014-09-28`）与 `configs/holiday_calendar.json` 在 `2014-04-01 ~ 2014-10-07` 区间完全一致。
2. **早期周期率分母为零与训练内中位数回填**：当 `m = 4`（2014 年 4 月）时，`hist` 仅含 `2014-03-31` 一天，`denom = hist["month"].nunique() - 1 = 0`，导致 `day=31` 出现除零（被 NaN/中位数链路吸收）且 4 月 1–30 日均缺失；随后 `d[c].median()` 使用截止日 `<= cutoff` 内后续月份（5 月至 `cutoff+1` 月）已填充值的中位数回填 4 月——这**不构成测试期未来标签泄漏**（所有 `> cutoff` 标签在计算前已抹除），但属于训练窗口内的轻微时间前视与早期样本不稳定（如 `2014-05-05` 的 `redeem_dayrate = 2.2202`）。
3. **严重共线性与早期样本不足**：`P24` 含 7 个 `weekday_onehot` + 截距项 + `dis_from_middleofweek`，设计矩阵在 9 月训练期（`n=153`）秩仅 `22/25`（条件数 `4.89e+17`），在首折 `month_2014-05`（`n=30`）秩仅 `18/25`（`R19` 秩 `14/20`），依赖 `lstsq` 最小范数 SVD 解。后续优化分支将重点验证正则化、周期率平滑与特征消融。

---

## 2. 11 折统一离线代理回测结果与对照

在项目统一 11 折回测（4 个月折 + 7 个周滚动折，严格 `<= cutoff` 零泄漏）中，将 `chuanyu_reconstructed` 及其两个消融变体（`chuanyu_p19`、`chuanyu_start_mar01`）与仓库核心基准横向对比：

| 模型 | 成熟选型分 (`<=07-31`，离线代理) | 选型申购 | 选型赎回 | 8月 Holdout (`month_08`) | 4月均值 | 7周滚动均值 | 11折 P/R Bias | 真实线上成绩 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`chuanyu_reconstructed` (P24+R19, 03-31)** | **145.57** | 145.11 | **145.94** | **157.66** | 146.91 | 149.64 | `+8.2% / +0.4%` | **143.5028（本阶段）** |
| `chuanyu_p19` (P19+R19, 03-31) | 143.63 | 140.80 | **145.94** | 157.43 | 145.30 | 148.95 | `+9.1% / +0.4%` | — |
| `chuanyu_start_mar01` (P24+R19, 03-01) | 137.90 | 150.55 | 127.54 | 151.53 | 138.38 | 138.00 | `+4.5% / +6.9%` | — |
| `ref_stage52_hybrid` (Stage 5.2 固定对照) | 152.57 | 173.77 | 135.22 | **169.33** | 152.58 | 157.85 | `-2.7% / +2.6%` | **141.0157** |
| `ref_ledger_m2e` (Stage A 固定对照) | **157.03** | 171.78 | 144.95 | 163.61 | **157.37** | 155.33 | `+1.2% / +0.0%` | 未单独提交 |
| `ref_itransformer` (Stage 6.5 固定对照) | 146.80 | **178.24** | 121.07 | 153.32 | 141.43 | 154.17 | `+0.5% / -8.5%` | **125.5343** |
| `ref_gemini_v1` (V1 固定对照) | 140.71 | 147.44 | 135.21 | 167.74 | 145.12 | 150.75 | `+4.7% / +2.6%` | **140.6838** |

### 关键机制发现
1. **赎回侧 11 折离线代理分全场第一（`145.94`）**：`chuanyu_reconstructed` 在高权重（0.55）的赎回端成熟选型分达到 **`145.94`**，领先 `Stage 5.2 Hybrid (135.22)` **`+10.72` 分**，且 11 折赎回 Bias 仅 `+0.4%`（近乎零偏）。
2. **`feature_start = 2014-03-31` 显著优于 `2014-03-01`**：从 `2014-03-01` 起算会引入 3 月高流量爆发期的周期率扭曲，导致赎回选型分暴跌 `-18.40` 分（`145.94 -> 127.54`），8 月 Holdout 下降 `-6.13` 分。
3. **为何 11 折离线总分（`145.57`）低于 `Stage 5.2`（`152.57`），线上却反超 `+2.49` 分（`143.50` vs `141.02`）**：
   - `chuanyu_reconstructed` 采用 4–8 月整段无权线性回归，在 5–8 月缓步下行期呈现出 `+8.2%` 申购正偏，拖累了历史申购代理分；
   - 其在 9 月给出的锚定均值（`P 2.723 亿分 / R 2.743 亿分`）高于仅锚定近期低谷的 `Stage 5.2`（`P 2.523 亿分 / R 2.624 亿分`），叠加 `09-28` 调休周日赎回（`4.303 亿分`，`+13.3%`）与 `09-08` 中秋温和回落（`1.68 / 1.75 亿分`），这些差异可能与线上反超有关。平台只提供总分，各日期的得分贡献未知。

---

## 3. 复现命令与产出清单

```bash
python3 -m experiments.chuanyu_reconstructed --raw "Purchase Redemption Data"
```

- 模型与实验：`src/models/chuanyu_reconstructed.py`、`experiments/chuanyu_reconstructed.py`
- 单元测试：`tests/test_chuanyu_reconstructed.py`（严格 `<= cutoff` 多截止日防泄漏扰动测试、端到端原始表聚合复现与临时文件 SHA256 原子保护测试、完整 11 折日期覆盖与逐日复算校验、日历与距离截断规则校验）
- 9 月提交文件：`results/submissions/chuanyu_reconstructed/chuanyu_reconstructed.csv`（SHA256 `290b8060129fc008c6371bb2bbe3f76083fe0337d245bb475e6838c4c368803e`）
- 实验指标：`results/metrics/chuanyu_reconstructed/`（`summary.csv`、`fold_metrics.csv`、`daily_backtest.csv`、`september_comparison.csv`、`reproducibility.json`）
- 线上成绩台账：`results/submissions/online_submissions.json`

跨平台复核：Windows 的 OLS 重训与归档逐日比较，申购、赎回最大差分别为 4.77e-7、7.16e-7 分。浮点尾数随 LAPACK 实现变化；正式导出仍必须匹配原 SHA256。
