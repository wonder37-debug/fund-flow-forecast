# Chuanyu 特征迁移实验

**只保留一个申购候选。** 用 25% 的 LightGBM 申购和 75% 的原始 OLS 申购，赎回逐行沿用线上最高分方案。对照最高分方案的对应列，申购在四个自然月全胜，在七个重叠滚动窗中赢六次。9 月申购总量比最高分方案低 0.87%。赎回侧的 XGBoost 在历史成熟窗领先，却在 8 月整月回落 20.69 个赎回分，继续使用 Stage 5.2 Hybrid 赎回。[候选 CSV](../results/submissions/chuanyu_model_transfer/purchase_LightGBM_clean_w25.csv) · [逐折明细](../results/metrics/chuanyu_model_transfer/fold_metrics.csv)

## 线上与离线对照

天池测评最高分方案为原始 Chuanyu OLS 申购搭配 Stage 5.2 Hybrid 赎回，154.1104。原始 OLS 为 143.5028，完整 Stage 5.2 为 141.0157。优化版 Chuanyu 曾以 161.63 的成熟综合代理分获得线上 120.4943。本实验的 25% LightGBM 申购候选随后实测 148.4489，比最高分方案低 5.6615。9 月只使用各模型预测。[线上台账](../results/submissions/online_submissions.json)

| 已冻结对照 | 成熟自然月综合代理 | 成熟滚动窗综合代理 | 8 月整月综合代理 | 天池测评 |
|---|---:|---:|---:|---:|
| 线上最高分方案的两列 | 134.68 | 144.66 | 166.60 | **154.1104** |
| 原始 Chuanyu OLS | 143.33 | 147.80 | 157.66 | 143.5028 |
| 优化版 Chuanyu | 163.92 | 159.34 | 169.17 | 120.4943 |

每折只比较同一预测日。下文的“申购分”和“赎回分”均为独立目标代理；换算成综合分增量分别乘 0.45、0.55。每个模型跑 4 个自然月、7 个滚动窗及 9 月部署，不同起点的历史窗口共享部分日期。成熟窗口以预测末日不晚于 2014-07-31 界定，包含 5、6、7 月整月和 6 月 21、28 日起报的两个 30 天窗。8 月早已被项目反复观察，只作诊断。

## 四组特征怎样比较

全部方法使用同一训练窗口，首日为 2014-04-01，末日为预测起点前一日。各折训练标签有 30 至 153 个自然日。申购和赎回独立拟合。每个目标除以该折训练均值后拟合，预测时还原为分。SVR 的 StandardScaler 只在该折训练行拟合。六类模型在四组特征上均实际拟合和预测，共 576 次基础拟合。CPU 运行 OLS、SVR、LightGBM、CatBoost、XGBoost；TabPFN 使用本地 v2 权重和 RTX 4070 Laptop GPU，每次使用 2 个 ensemble members。运行环境与种子均已归档。[配置](../configs/chuanyu_model_transfer.json) · [特征列与输入 文件标识](../results/metrics/chuanyu_model_transfer/design.json)

| 特征组 | 申购 / 赎回维数 | 输入 |
|---|---:|---|
| Stage 3 | 48 / 48 | 复用七组多步特征，包括日历、滞后、滚动、趋势、统计模型、业务量和外部量。滞后等统计使用起点前历史，保留既有预热窗口 |
| original | 24 / 19 | 原始 Chuanyu 列清单，包含日历距离、交互、周期率 |
| clean | 24 / 19 | 同一列清单，仅用既有因果收缩周期率替换两个原周期率 |
| combined | 74 / 69 | 原始列、两个收缩率及 Stage 3 特征合并 |

Chuanyu 特征从 3 月 31 日开始。为让学习器在训练时看到与部署一致的信息，每个训练月都从上月底起报生成该月特征，每个训练日只出现一次。预测窗口则从其实际起点一次性生成全部未来行，包括跨月滚动窗。对输入先截去起点以后的全部流水和业务变量，再调用特征函数；历史标签在特征构造后按日期连接。原始 OLS 历史实现另作冻结对照，保留其中的折内中位数回填。新拟合的 original 使用原列和该历史起点能算出的回填值。两者单独记录，便于区分模型迁移与训练行处理的影响。按原算法另行重训的 OLS，在 11 折及部署期逐日复核中最大金额差为 0.0000021 分。[冻结对照与本机重训](../results/metrics/chuanyu_model_transfer/controls.csv)

## 同一模型换特征后的结果

下表为纯模型预测相对线上最高分方案对应列的成熟自然月平均分差。各组用完全相同的训练日、真实金额和预测日。完整结果另含成熟周窗、月偏差、零分日比例、最差月和 9 月相对变化。[完整比较](../results/metrics/chuanyu_model_transfer/comparison.csv)

| 目标 | 模型 | Stage 3 | original | clean | combined |
|---|---|---:|---:|---:|---:|
| 申购 | CatBoost | +0.51 | +14.64 | +17.14 | +2.67 |
| 申购 | LightGBM | +11.43 | +15.60 | +19.00 | +18.26 |
| 申购 | OLS | -76.74 | -0.14 | -0.33 | -102.57 |
| 申购 | SVR | -10.91 | +11.49 | +13.91 | -10.12 |
| 申购 | TabPFN | +1.46 | +17.08 | +16.52 | +6.06 |
| 申购 | XGBoost | +5.72 | +16.74 | +22.04 | +15.06 |
| 赎回 | CatBoost | +12.91 | +20.12 | +16.34 | +16.49 |
| 赎回 | LightGBM | +14.75 | +17.04 | +10.10 | +17.76 |
| 赎回 | OLS | -65.82 | +17.43 | +15.66 | -55.15 |
| 赎回 | SVR | +0.41 | +16.83 | +12.14 | +3.90 |
| 赎回 | TabPFN | -1.04 | +24.54 | +20.83 | +10.79 |
| 赎回 | XGBoost | +20.78 | +24.87 | +13.30 | +24.02 |

申购 LightGBM 使用原始周期率时，成熟自然月比最高分方案高 15.60 分，成熟周窗低 1.89 分。只替换两个周期率后，分别高 19.00 和 18.94 分。TabPFN 使用原始特征时在两类窗也有收益（+17.08、+9.03）；加入全套特征后其成熟自然月增益缩至 6.06 分。OLS 加入高维组合后两个目标都显著恶化。最早折只有 30 个训练日，组合有 69 至 74 列，估计很容易受共线性和短样本影响。逐日预测保留了这些失败结果。

## 缩小模型改动

第一轮按成熟自然月和成熟周窗中较小的一项平均提升排序，同时检查至少两个月获胜、最差月损失、月度绝对偏差和部署资金水平。原先同时对比了纯模型与 25% 模型权重两个方案。排名第一的是申购 LightGBM clean 和赎回 XGBoost original。两份纯模型输出作为诊断归档。[首轮结果与指纹](../results/metrics/chuanyu_model_transfer/nominations.json)

只对这两种模型进一步做单因素实验，保留原训练窗口。以下每格依次给出成熟自然月、成熟滚动窗和 8 月整月相对于最高分方案列的目标代理分差。移除周期率时其他特征不变；缩小树时，LightGBM 的 num_leaves 从 7 降到 3，XGBoost 的 max_depth 从 2 降到 1；校准总量时仅按最高分方案的同窗预测总量等比例缩放。8 月已被查看，这轮属于探索性分析。[逐折消融](../results/metrics/chuanyu_model_transfer/refinement_folds.csv) · [逐日预测](../results/metrics/chuanyu_model_transfer/refinement_daily.csv)

| 单因素变化 | 申购 LightGBM | 赎回 XGBoost |
|---|---:|---:|
| 原设置 | +19.00 / +18.94 / −2.15 | +24.87 / +11.68 / −20.69 |
| 移除两个周期率 | +14.90 / +7.55 / +1.05 | +23.13 / +3.46 / −15.38 |
| 缩小树 | +18.40 / +14.12 / +4.30 | +25.40 / +4.84 / −14.46 |
| 采用最高分方案预测总量 | +16.91 / −4.08 / −9.66 | +8.74 / +7.66 / −4.49 |

直接替换全部申购时，成熟月收益集中在 5 月（+47.73），6、7 月分别仅 +5.51、+3.75；9 月单日相对变动最高达 38.33%。采用预先运行的 **25% LightGBM 权重**后，5、6、7 月申购分差分别为 +15.96、+4.31、+4.01，8 月 +4.88。七个滚动窗中唯一负值为 7 月 26 日起报的 −0.82。这个较低权重是在看过 8 月后，结合跨月稳定性作出的研究选择。它在成熟自然月、成熟周窗及 8 月整月的**综合代理**增量分别为 +3.64、+2.79、+2.19。

9 月日均申购从最高分方案的 272.30 万元变为 269.92 万元，逐日差异范围 −5.88% 至 +9.58%。赎回和日期列按原 CSV 的文本逐行复用。候选 文件标识 为 `c2cab0ffa97b1f8fcf79d3152268086d3ad6e52af2842aefbb555a33d5dbda71`。赎回纯模型在 8 月的明显退化、低权重方案在 8 月仅 +0.04 的赎回分差，都不足以支持动用一次单独提交。此轮未引入其他神经网络。[候选清单](../results/metrics/chuanyu_model_transfer/candidates.json)

## 复现

使用本项目的原始流水生成 `data/processed/daily.parquet`，指纹为 `0c1f10537c2e3dfd9120df01c4e5ef28206b9da01ddd7ced82af5c588a3e3ccc`。CPU 环境基于 requirements-stage3.txt，另用 CatBoost 1.2.8、XGBoost 3.1.3，具体以各模型 env 文件为准。先准备同一批矩阵，在 CPU 环境分别执行下列命令。

```powershell
python -m experiments.chuanyu_model_transfer prepare
foreach ($model in 'OLS','SVR','LightGBM','CatBoost','XGBoost') {
    python -m experiments.chuanyu_model_transfer $model
    if ($LASTEXITCODE -ne 0) { throw "$model failed" }
}
```

在项目既有 Stage 6.1 GPU 环境中运行下一步。实际环境为 PyTorch 2.8.0+cu128、TabPFN 2.0.9、scikit-learn 1.6.1；CPU 环境为 scikit-learn 1.7.2。GPU 环境需要能导入项目的 LightGBM 依赖。两套解释器直接读取准备步骤生成的相同矩阵。权重指纹在初始化前校验。[TabPFN 环境](../results/metrics/chuanyu_model_transfer/env_TabPFN.json)

```powershell
$env:TABPFN_DISABLE_TELEMETRY='1'
$env:HF_HUB_OFFLINE='1'
python -m experiments.chuanyu_model_transfer TabPFN --checkpoint .venv/stage61-gpu/tabpfn-v2-regressor-2noar4o2.ckpt
```

回到 CPU 环境汇总结果。每次 prepare 之后重跑全部模型，使缓存、配置与结果一致。

```powershell
python -m experiments.chuanyu_transfer_refinement
python -m experiments.chuanyu_transfer_selection
python -m pytest -q
```
