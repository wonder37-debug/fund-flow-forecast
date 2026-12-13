# 资金流入流出预测最终报告

**后续研究的 [rest_salary_calendar_no25](cahe_learning.md) 实测 161.1203 分，为当前自主方案最高分。** CAHE-CP-Huber 实测 158.6410 分，相对冻结研究基线 CAHE（157.1242）提升 1.5168 分。CP-Huber 只替换申购线性底座。下文架构与权重章节描述冻结 CAHE。[CP-Huber 提交 CSV](../results/submissions/cahe_purchase_huber/cahe_cp_huber_201409_NO-GO.csv) · [冻结 CAHE CSV](../results/submissions/deep_closeout/final_mech1_neural_pair_P10.csv) · [成绩台账](../results/submissions/online_submissions.json)

## 线上成绩

| 正式名称 / 提交方案 | 天池测评成绩 | 提交文件 |
| --- | ---: | --- |
| CP-iTransformer，双目标五种子均值 | 119.6580 | [CSV](../results/submissions/deep_closeout/final_itransformer_5seed.csv) |
| CP-iTransformer + CP-MLP，双目标五种子等权融合 | 116.8634 | [CSV](../results/submissions/deep_closeout/final_neural_pair_5seed.csv) |
| CAHE-Base，CP-OLS + 经 WHC 校准的 TNE | 156.8797 | [CSV](../results/submissions/chuanyu_generalization/mech1_chP_s52R_weekdayHolidayCal.csv) |
| CAHE（冻结基线） | 157.1242 | [CSV](../results/submissions/deep_closeout/final_mech1_neural_pair_P10.csv) |
| **CAHE-CP-Huber** | **158.6410** | [CSV](../results/submissions/cahe_purchase_huber/cahe_cp_huber_201409_NO-GO.csv) |

原 CAHE 与两份纯神经提交均用 30 天归档预测重建并与提交原件逐字节核对。台账保存模型配置和预测来源。两份纯神经提交将金额按最近整数导出。CAHE 保留原始小数字符串并输出无表头的 `YYYYMMDD,申购,赎回` 三列，金额单位沿用竞赛原数据的分。

## 数据预处理、探索与 CP Features

原始用户流水按报告日期聚合。日表包含申购、赎回及业务拆分、用户与余额指标，并按日期关联收益率及 Shibor。EDA 比较了原值与对数尺度的趋势、星期和月内周期、节前节后、调休及渠道异常。公开研究表包含日汇聚后的结果，原始明细及可重建数据保留在本地。回测在各起报日截断观测，月窗与重叠周窗分开解释。[数据审计](data_audit.md) · [EDA 与图表](eda_report.md) · [评估协议](evaluation_protocol.md)

CP Features（Calendar and Periodicity Features）将星期、月内位置、节假日、调休、节前节后距离及交互，与星期申购率 `purchase_weekdayrate` 和月日赎回率 `redeem_dayrate` 组合。CP-OLS（Calendar and Periodicity-enhanced OLS）沿用开源方案的日历与周期特征构造和最小二乘思路，项目将其复现为可运行模块，核对原始结果并保留固定特征列。冻结 CP-OLS 申购以 2014-03-31 为特征起算日，2014-04-01 至 2014-08-31 为拟合区间。迁移实验将 CP Features 用于 Ridge、LightGBM、CatBoost、SVR 等，保留固定 OLS 对照、逐折指标与候选的线上结果。[ChuanyuXue 开源方案](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline) · [项目复现](chuanyu_reconstructed_experiments.md) · [模型迁移](chuanyu_model_transfer.md)

本项目后续完成了逐起报周期率构造、深度残差模型与特征消融、五种子集成、分目标选择、WHC 校准和最终融合。CP 系列、TNE、WHC 和 CAHE 均为本项目的描述性名称。CP-OLS 延续原方案，TNE 继承项目原四模型融合的赎回分支。

## CAHE 架构

```mermaid
flowchart LR
    D["历史日表与已知日历"] --> F["CP Features"]
    D --> H["历史业务与金融输入"]
    F --> O["CP-OLS"]
    F --> I["CP-iTransformer · 五种子均值"]
    F --> M["CP-MLP · 五种子均值"]
    H --> I
    H --> M
    O --> P["日期感知申购融合<br/>普通日 90% / 5% / 5%<br/>保护日 100% CP-OLS"]
    I --> P
    M --> P
    F -->|日历保护规则| P
    D --> T["TNE · 赎回<br/>CatBoost / LightGBM / NLinear / MiniSOFTS · 各 25%"]
    D -->|历史假日与 28 天水平| W["WHC · 仅校准星期一至五的法定假日<br/>25% TNE / 75% 历史假日水平"]
    T --> W
    P --> S["2014 年 9 月 30 天申购与赎回 CSV"]
    W --> S
```

### 申购

普通日采用 90% CP-OLS、5% CP-iTransformer、5% CP-MLP。只要日历表中的 `is_holiday`、`is_makeup_workday`、`is_pre_holiday`、`is_post_holiday` 任一成立，就保留 CP-OLS 金额。节前/节后由项目日历围绕假期块计算，包含各侧三个自然日。最终保护日是 9 月 3–11 日及 28–30 日，共 12 天。9 月 28 日兼有调休与节前标记。剩余 18 天执行加权融合，常规周末按同一规则判断。[项目日历](../src/features/calendar.py) · [冻结融合规则](../experiments/deep_closeout_evaluation.py)

| 正式模型 / 目标 | 冻结配置 | 历史输入 | 隐藏维度 | checkpoint 更新数 |
| --- | --- | ---: | ---: | ---: |
| CP-iTransformer，申购 | `inverted_separate`，独立目标子网 | 28 天 | 16 | 80 |
| CP-MLP，申购 | `mlp_long` | 56 天 | 16 | 80 |
| CP-iTransformer，赎回诊断提交 | `inverted_long`，共享参数 | 56 天 | 16 | 800 |
| CP-MLP，赎回诊断提交 | `mlp_wide` | 28 天 | 32 | 80 |

每行均使用 seed 42、1024、2024、77、314 等权平均。网络以星期金额为底座，预测对数残差并截断在 ±1 后还原金额。冻结配置使用 AdamW、学习率 0.001、weight decay 0.01、batch 32、梯度裁剪 1、Huber delta 0.25 及余弦调度。CP-iTransformer 使用 1 层、2 头和 dropout 0.15。所有历史业务变量、金融变量和逐起报 CP Features 的细节见训练代码和配置。[冻结配置](../results/metrics/deep_closeout/design.json) · [分目标选型](../results/metrics/deep_closeout/shortlist.csv) · [权重清单](../results/metrics/deep_closeout/weights.csv)

### 赎回

**TNE（Tree–Neural Ensemble）** 对 CatBoost、LightGBM、NLinear 和 MiniSOFTS 的赎回预测各取 25%，沿用原成员的训练、预测与同构假期调整。原实现对正金额的假期调整是仿射变换，对成员先校准再等权与原集成一致。MiniSOFTS 借鉴 SOFTS 的跨变量共享核心，使用本项目简化的平均聚合与融合。冻结的 TNE 赎回列来自四模型融合，经已归档的历史混合版传入 CAHE-Base 的父文件。[TNE 训练与成员配置](stage3.5_experiments.md#源码重建) · [TNE 归档链路](stage52_experiments.md#混合方案补充线上实验) · [父文件](../results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv)

**WHC（Weekday Holiday Calibration）** 在 2014-04-01 至 2014-08-31 的项目法定假日集合中取 9 个日期，分别为 4 月 5–7 日、5 月 1–3 日、5 月 31 日和 6 月 1–2 日。对每个历史假日 `h` 计算 `R(h) / mean(R[h−28, h−1])`，仅纳入分母为正的日期，历史假日可落在周末。倍率中位数为 0.5623483247896811。它乘以预测起点前 28 天（8 月 4–31 日）日均赎回 257810817.17857143 分，得到历史假日水平估计。

预测期仅在项目法定假日集合中且星期一至五的日期使用 `0.25 × TNE + 0.75 × 假日水平估计`。9 月只触发 8 日，从 230691098 分调整到 166407385.3647713 分。其余日期保留 TNE 金额，原实现对输出设 1 分正值下限。CAHE 与 CAHE-Base 的赎回列逐字节一致。[WHC 实现](../src/models/chuanyu_generalization.py) · [CAHE-Base 复现](../experiments/verify_mech1.py)

![最终提交的申购融合调整与 WHC 赎回单日调整](../results/figures/cahe_september_adjustments.png)

## CUDA 实验、消融与研究局限

首轮在 RTX 4070 Laptop GPU 做了 288 次拟合。最终深度学习实验横跨 22 个配置，开发筛选 132 次拟合，固定结构后确认与部署 240 次，共 168,000 次更新。比较 28/56 天输入、完整/屏蔽/对角 Attention、独立目标子网、层宽深度、正则化、周期率、协变量和损失。22 个配置从 80 步延长到 800 步后，仅 1 个改善申购验证误差、4 个改善赎回验证误差。移除周期率令基础 iTransformer 的 80 步验证误差从 0.221/0.384 增至 0.224/0.389，数字分别对应申购/赎回。[首轮结果](final_deep.md) · [结构对照与训练曲线](deep_closeout.md)

![收敛曲线及跨月代理分变化](../results/metrics/deep_closeout/curves_and_transfer.png)

普通日加入 10% 双神经组合后，相对 CAHE-Base 的 7 月和 8 月申购代理分分别增加 4.55、1.78，赎回分别下降 6.50、2.92。8 月只混入星期基准的申购代理分提升 1.99，高于神经组合，因而冻结的历史晋级规则没有放行。后续实际测评分支持当时冻结 CAHE 作为课程发布。纯神经双目标提交的线上分更低，符合保留 TNE + WHC 赎回分支的结果。单次 9 月实测、有限的月窗、重叠周窗及未知的逐日线上真值限制了归因，也无法验证下一月份的收益。线上总分与历史单目标代理分各用自己的口径。[代理分逐折明细](../results/metrics/deep_closeout/folds.csv) · [离线与线上反转](online_reversal_audit.md)

## CP-Huber 复现

普通日使用 90% CP-Huber、5% CP-iTransformer、5% CP-MLP。保护日只用 CP-Huber。赎回仍使用原 CAHE 的 TNE + WHC。单次线上提升独立于保留的离线 NO-GO 判定。[逐折证据](cahe_purchase_huber.md) · [研究交接](research_handoff.md)

```shell
python -m experiments.cahe_purchase_huber --out data/cache/cahe_huber_backtest
python -m experiments.verify_cahe_purchase_huber --output data/cache/cahe_huber_september
```

9 月命令重新拟合线性分支，按数值容差核对融合申购，再核验归档 SHA256 与 30 行赎回字段，导出沿用原件精度。

## 无训练复现与归档

在仓库根目录用已安装项目依赖的 Python 运行。

```powershell
python -m experiments.verify_cahe --output data/cache/cahe_reproduced
```

脚本从冻结的 9 月逐日表与 CAHE-Base 生成三份提交，核对融合数值与提交原件字节。普通日按归档的小数字符串序列化，保护日沿用 CP-OLS 原始字节，赎回沿用 CAHE-Base 原始字节。这样避免浮点数解析与重新输出改写末位，例如 9 月 6 日。输出选项允许重复写入已有相同结果的目录，发现内容冲突就报错。省略 `--output` 时只核验。

有原始日表与本地权重时，可同时核验模型和历史校准链路。使用 CUDA 版 PyTorch 及项目依赖执行 checkpoint 回放。两次回放均核对 checkpoint 清单和预测误差，默认只读取归档。权重推理与归档金额按相对容差比较，最终 CSV 使用冻结归档精度做逐字节核验。

```powershell
python -m experiments.verify_mech1
python -m experiments.final_deep_replay --weights checkpoints/final_deep
python -m experiments.deep_closeout_replay --weights checkpoints/deep_closeout
python -m experiments.verify_cahe
```

CAHE 的申购取 `checkpoints/deep_closeout` 中 `confirm_inverted_separate_2014-09-01_*_80.pt` 和 `confirm_mlp_long_2014-09-01_*_80.pt` 两组各五个权重。赎回复用冻结的 TNE 金额与 WHC 校准。首轮 288 份与最终实验 768 份权重保存在本地 `checkpoints/final_deep` 与 `checkpoints/deep_closeout`。后者 ZIP 为 `checkpoints/deep_closeout-768.zip`。Git 保存配置、权重清单、训练曲线、逐日与逐折结果和已评分 CSV。报告输出与临时候选使用独立目录。[完整研究索引与名称映射](research_closeout.md)

## 技术来源

- ChuanyuXue，资金流入流出预测开源 baseline，CP Features 与 CP-OLS 的设计依据。[原始项目](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline)
- Liu 等，*iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*，ICLR 2024。CP-iTransformer 沿用变量 token 的思路并适配项目残差与日历输入。[论文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2ea18fdc667e0ef2ad82b2b4d65147ad-Abstract-Conference.html) · [官方实现](https://github.com/thuml/iTransformer)
- Zeng 等，*Are Transformers Effective for Time Series Forecasting?*，AAAI 2023。NLinear 为归一化的直接多步线性模型。[论文](https://doi.org/10.1609/aaai.v37i9.26317) · [官方实现](https://github.com/cure-lab/LTSF-Linear)
- Han 等，*SOFTS: Efficient Multivariate Time Series Forecasting with Series-Core Fusion*，NeurIPS 2024。MiniSOFTS 为本项目轻量化实现。[论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/754612bde73a8b65ad8743f1f6d8ddf6-Abstract-Conference.html) · [官方实现](https://github.com/Secilia-Cxy/SOFTS)
- Prokhorenkova 等，*CatBoost: Unbiased Boosting with Categorical Features*，NeurIPS 2018。[论文](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html) · [项目](https://github.com/catboost/catboost)
- Ke 等，*LightGBM: A Highly Efficient Gradient Boosting Decision Tree*，NeurIPS 2017。[论文](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [项目](https://github.com/microsoft/LightGBM)
