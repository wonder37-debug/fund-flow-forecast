# Stage 6.1 TabPFN-TS 独立预测

**保留 Stage 5.2 为首选。** 180 天历史、4 成员的统计底座残差模型在两组窗口的指数代理均超过 四模型融合 和修复版 ReferenceBaseline，但分别落后 Stage 5.2 约 5.07 和 5.65 分，严重误差日也更多。单独加入历史金融指标在两组窗口均有收益，人均化在两组窗口均退步。

运行器按候选配置和窗口在 D 盘工作区的 `data/cache/stage61` 保存逐折断点。相同输入、源码、配置和运行环境下，重复原命令可复用已完成的预测。

## 真实 GPU 回测结果

开发窗选出 `history_route_residual_ensemble4`。下表依次列出四个自然月和七个滚动窗的等折均值，指数代理越高越好，MAPE 和 Bad Day Rate 越低越好。

| 方案 | 指数代理 | 加权 MAPE | Bad Day Rate | 申购 MAPE | 赎回 MAPE |
|---|---:|---:|---:|---:|---:|
| history_route_residual_ensemble4 | 147.50 / 151.96 | 19.05% / 18.49% | 20.81% / 19.71% | 16.70% / 16.30% | 20.97% / 20.28% |
| official | 128.95 / 137.52 | 24.27% / 21.78% | 29.07% / 26.45% | 19.22% / 17.51% | 28.41% / 25.28% |
| route_special | 150.54 / 151.55 | 18.44% / 18.58% | 20.63% / 19.26% | 15.25% / 17.07% | 21.05% / 19.81% |
| stage52 | 152.57 / 157.61 | 19.20% / 18.03% | 18.59% / 16.17% | 15.58% / 14.84% | 22.17% / 20.65% |
| four_model_ensemble | 145.12 / 150.75 | 20.29% / 19.13% | 22.23% / 17.45% | 17.99% / 17.28% | 22.17% / 20.65% |
| champion_baseline | 145.60 / 145.66 | 20.61% / 21.59% | 23.55% / 22.50% | 17.23% / 16.39% | 23.38% / 25.85% |
| champion_original | 135.52 / 139.07 | 21.64% / 22.89% | 28.80% / 24.52% | 19.13% / 19.50% | 23.69% / 25.67% |

## 配对消融

数值为相对父配置的指数代理变化（分）。消费拆分只改变赎回，分群和人均化均作用于两个目标。

| 候选 | 父配置 | 自然月 Δ | 滚动窗 Δ |
|---|---|---:|---:|
| all_covariates | history | +2.71 | +2.28 |
| balance | history | -1.34 | +0.15 |
| calendar | official_180 | +13.53 | -5.20 |
| calendar_lags | calendar | -3.47 | +3.14 |
| calendar_rolling | calendar_lags | -2.64 | -0.68 |
| channels | history | -0.68 | +0.20 |
| financial | history | +1.92 | +2.45 |
| groups | calendar | -1.56 | +3.69 |
| groups_split | groups | +1.60 | +1.79 |
| groups_split_per_capita | groups_split | -5.70 | -1.30 |
| history | calendar_rolling | +2.31 | +1.12 |
| history_route_residual | history | +0.46 | +3.29 |
| history_route_residual_120 | history_route_residual | +0.53 | -1.69 |
| history_route_residual_240 | history_route_residual | +0.45 | -9.26 |
| history_route_residual_90 | history_route_residual | +2.32 | -2.15 |
| history_route_residual_ensemble16 | history_route_residual | +0.65 | -0.09 |
| history_route_residual_ensemble4 | history_route_residual | +0.05 | +0.39 |
| history_route_residual_full | history_route_residual | -1.99 | -12.88 |
| history_route_residual_mean | history_route_residual | -0.90 | -0.35 |
| official_180 | official | +8.31 | +12.38 |
| per_capita | calendar | -9.15 | -8.60 |
| split_redeem | calendar | +1.31 | -0.00 |
| users | history | -0.93 | +0.37 |

共 24 个 TabPFN 配置。设备为 NVIDIA GeForce RTX 4070 Laptop GPU，PyTorch 2.8.0+cu128，CUDA 12.8，进程峰值 CUDA 张量占用 140.0 MiB。本次执行耗时 579.5 秒。9 月输出为 30 行整数分，线上分数未知。

[逐日预测](../results/metrics/stage61/daily_predictions.csv) · [逐折指标](../results/metrics/stage61/fold_metrics.csv) · [消融差值](../results/metrics/stage61/ablation.csv) · [配置与指纹](../results/metrics/stage61/manifest.json) · [9 月预测](../results/submissions/stage61/tabpfn_ts.csv)

## 实验口径

原版使用 `tabpfn-time-series==1.0.6`、`tabpfn==2.0.9` 和论文指定的 `2noar4o2` checkpoint。按官方示例输入时间索引、周期日历和从历史目标频谱提取的最多 5 组周期特征。申购、赎回各预测一次，原版采用默认 8 个 ensemble 成员和中位数。实验在本机使用 `LOCAL` worker 逐序列推理，模型只读取本地 checkpoint。 [论文附录 A.3](https://arxiv.org/html/2501.02945v5#A3) · [官方 v1.0.6](https://github.com/PriorLabs/tabpfn-time-series/tree/v1.0.6)

回测沿用 Stage 5.2 的 5–8 月四个自然月，以及 6 月 21 日到 8 月 2 日每周开始的七个 30 天滚动窗口。每折以起点前一日为截止，一次预测全窗。选优只取 7 月 31 日及以前完整结束的三个月窗和两个滚动窗，两组指数代理均分等权。跨入 8 月的窗口留作观察。此前实验已用过 8 月数据，滚动窗之间也有重叠。对照从已存逐日记录回放，逐折核对原始标签与已发布的指数代理、MAPE 和 Bad Day Rate。 [Stage 5.2](stage52_experiments.md) · [ReferenceBaseline 修复](reference_repair.md)

## 消融设置

- **日历与历史特征。** 依次加入法定节假日、补班、工作日及月末标记，再加入 Stage 3 的截止日滞后、目标同星期滞后、滚动统计及周/月趋势。训练目标日只保留一行，使用在 1–31 天间确定性轮转的预测跨度匹配一个更早起点。每行的未知动态量都由该起点之前含当天的观察值计算。基准增强窗口为 180 个目标日。 [Stage 3 多步特征](stage3_features.md)
- **交易及金融协变量。** 固定历史特征组，分别加入已有银行卡申购及转出占比、观察及赎回人数近期变化、日人均余额的 7/28 日比值，以及历史 7 日收益率和隔夜 SHIBOR 均值。也测试全部加入。 [EDA](eda_report.md)
- **目标拆分。** 固定日历模型，沿用最高分方案版本的非全零用户日、以截止日前最大单日赎回额 500 万分划分大小额。独立比较消费和转出拆分、分群及人均化，并测试组合。人均预测使用非全零观察人数作分母，再乘用截止日前 28 天线性趋势外推的人数。 [开源参考方案研究](reference_experiments.md)
- **残差与调参。** `history_route_residual` 用相同历史特征预测 `log(实际金额 / route_special 前向预测)`，按 Stage 3 的 0.35 强度、±20% 上限还原，只改变普通日预测。首轮开发领先的候选继续比较 90/120/180/240 天或全部合格历史、4/8/16 个 ensemble 成员和均值／中位数点预测，每次只改一项。 [Stage 3 统计底座](stage3_summary.md)

## 复现

使用独立环境。TabPFN-v2 依赖 scikit-learn 1.6 系列，Stage 3/3.5 的环境用于已有对照的再生成。以下命令从有本地竞赛数据和 Stage 5.2 成员缓存的仓库根目录运行。

```powershell
$py = 'D:\ML\gpu-env\Scripts\python.exe'
$env:TEMP = (New-Item -Force -ItemType Directory data/cache/stage61-temp).FullName
$env:TMP = $env:TEMP
$env:HF_HOME = $env:TEMP
$env:CUDA_CACHE_PATH = $env:TEMP
$env:UV_CACHE_DIR = (New-Item -Force -ItemType Directory data/cache/stage61-uv).FullName
$env:PYTHONPATH = (New-Item -Force -ItemType Directory data/cache/stage61-deps).FullName
'torch' | Set-Content "$env:TEMP/excludes.txt"
uv pip install --python $py --target $env:PYTHONPATH --excludes "$env:TEMP/excludes.txt" -r requirements-stage61.txt
$weight = Read-Host '已校验的 2noar4o2 checkpoint 路径'
& $py -m experiments.stage61 --checkpoint $weight
```

若需从原 归档融合模型 归档重建成员缓存，在已有 Stage 5.2 实验环境运行 `python -c "from experiments.stage52_members import collect; collect().to_csv('data/cache/stage52_members_v2.csv', index=False)"`。运行器可用 `--daily`、`--raw` 和 `--members` 传入原工作区的对应路径。
