# Stage 6.4 · SOFTS 独立模型研究

## 修复后结论

继续保留 Stage 5.2。唯一新增对照 `groups_no_calendar` 保留相同样本、分群、网络、参数和三个 seed，只将未来日历输入置零。按原成熟窗规则它以 138.098 分入选，仅高于有日历分群的 138.066 分。8 月两个留出反而分别低 0.29 和 1.86 分。两种方案的差距不足以据此宣称日历有稳定收益。当前 [9 月候选](../results/submissions/softs/best.csv) 来自无日历分群；[初版候选](../results/submissions/softs/groups_original.csv) 保留原字节。两份不同文件均已由用户确认线上成绩为 **97.0927**，SHA256 已分别登记到[线上台账](../results/submissions/online_submissions.json)。

| 近 120 天、相同训练预算 | 成熟窗 | 全自然月 / 全周窗 | 8 月自然月 / 30 天 |
|---|---:|---:|---:|
| 总额、无未来日历 | 133.878 | 131.54 / 130.06 | 152.21 / 154.16 |
| 总额、有未来日历 | 131.972 | 128.77 / 126.43 | 152.38 / 156.84 |
| 分群、无未来日历 | 138.098 | 133.66 / 133.01 | 151.57 / 154.92 |
| 分群、有未来日历 | 138.066 | 132.28 / 131.14 | 151.86 / 156.77 |

无日历时分群提高成熟分 4.22，有日历时提高 6.09。固定分群后引入日历的差值为 −0.032，固定总额时为 −1.91。11 折及各 seed 的差值见 [ablation.csv](../results/metrics/softs/ablation.csv)。成熟窗高度重叠，以上为这批窗口的配对差值。

官方配置和轻量配置的成熟窗分数分别为 89.36 和 133.88。本实验直接训练锁定版本的官方网络，但同时改变了训练历史、lookback、层数和宽度、优化器、损失、batch 及训练轮数；这个比较只能支持**本任务中两个完整配置的排名**。单独的同条件宽度消融仅覆盖分群拆分配置的 16 与 32。原始 10 个配置、旧逐日预测和训练日志可在 [初版提交 1fb8d10](https://github.com/wonder37-debug/fund-flow-forecast/tree/1fb8d1001d03eef19178698434238d5df4a156d9/results/metrics/softs) 核对。

## 初版结果与判断（10 个配置）

**不建议用本次 SOFTS 替换 Stage 5.2。** 入选的 `groups` 用近 120 天训练、每次输入 28 天，在已知未来日历条件下分别预测大小额用户申购和赎回。其成熟窗指数代理 138.07，优于原 MiniSOFTS 单成员 7.23 分，仍落后 Stage 5.2 14.50 分。8 月两个留出低于原 MiniSOFTS 单成员，在全部周窗上的严重误差日加权比例也更高（27.5% 对 23.5%）。该组的 9 月原版文件线上成绩为 97.0927（用户确认）。

| 模型 | 成熟窗选型分 | 全自然月 / 周窗 | 8 月自然月 / 30 天 |
|---|---:|---:|---:|
| Chronos-2 固定组合 | 170.42 | 162.01 / 170.70 | 163.07 / 166.08 |
| Stage 5.2 固定混合 | 152.56 | 152.57 / 157.61 | 169.36 / 168.28 |
| TabPFN-TS 固定残差方案 | 152.29 | 147.50 / 151.96 | 148.24 / 164.08 |
| ChampionBaseline 修复版 | 140.43 | 145.60 / 145.66 | 161.39 / 160.12 |
| **增强 SOFTS（groups）** | **138.07** | **132.28 / 131.14** | **151.86 / 156.77** |
| ChampionBaseline 原版 | 134.04 | 135.52 / 139.07 | 152.28 / 147.15 |
| 轻量 SOFTS（light） | 133.88 | 131.54 / 130.06 | 152.21 / 154.16 |
| MiniSOFTS 按样本起点重训 | 133.18 | 135.46 / 141.44 | 157.60 / 159.76 |
| MiniSOFTS 历史固定单成员 | 130.83 | 133.38 / 142.38 | 155.04 / 162.41 |
| 官方 SOFTS | 89.36 | 96.20 / 102.82 | 142.79 / 151.96 |

### 配对消融与 seed 稳定性

各差值取相同窗口上三 seed 平均预测的分数，再按对应窗口族汇总。原始消融表另保留每个 seed 的同折差值。

| 只改变的一项 | 成熟窗 Δ | 全自然月 Δ | 全周窗 Δ |
|---|---:|---:|---:|
| 完整历史 → 近 120 天 | +28.02 | +6.50 | +21.53 |
| 开放未来日历 | −1.91 | −2.78 | −3.63 |
| 按大小额分群 | +6.09 | +3.51 | +4.71 |
| 继续将赎回拆成消费、转出 | −6.15 | −2.26 | −6.44 |
| 在分群拆分上加入历史金融通道 | +0.12 | −0.36 | −0.16 |
| 同容量关闭跨通道交互 | −0.30 | −0.45 | −0.23 |
| 分群拆分上将宽度 16 增至 32 | +3.63 | +10.73 | +6.30 |

近期训练历史和分群的收益与 ChampionBaseline 的近期水平、Chronos-2 的分群方向一致。TabPFN-TS 上有效的金融指标在此架构几乎没有增益；Chronos-2 上有效的消费拆分也未迁移。STAR 相对独立通道的开发收益只有 0.30 分，按单 seed 比较方向也会变化。以上是给定父配置上的边际结果，初版缺少的无日历分群对照已在上方补齐。

入选配置三个单 seed 的开发分按 42 / 1024 / 2024 依次为 135.67 / 134.80 / 130.94，平均预测为 138.07。MiniSOFTS 重训的单 seed 为 131.55 / 131.15 / 131.13，官方模型为 86.46 / 87.53 / 90.56。三 seed 能观察初始化及抽样敏感性；五个成熟窗在日期上重叠，不足以据此估计独立泛化误差。

### 实测算力与容量

在 RTX 4070 Laptop GPU、PyTorch 2.8.0+cu128 上完成 330 次回测训练及 3 次 9 月重训。保存的 333 次记录累计 CUDA event 时间 138.14 秒，同步 wall time 138.43 秒，均不含数据准备和落盘。峰值已分配显存 22.19 MiB。正式日志按首个完成的断点计时，未计入排错和缓存回放时间。

| 结构 | 参数（30 / 31 天预测头） | 峰值已分配显存 MiB |
|---|---:|---:|
| 官方 SOFTS | 281118 / 281247 | 22.19 |
| 原 MiniSOFTS 类 | 4014 / 4047 | 18.56 |
| 轻量 SOFTS（light） | 3199 / 3216 | 17.59 |
| 入选增强版（groups） | 3199 / 3216 | 17.80 |
| 宽度 32 的增强版 | 9935 / 9968 | 18.44 |

## 模型和训练的差异

[Han 等，NeurIPS 2024，§3、§4、附录 B](https://proceedings.neurips.cc/paper_files/paper/2024/file/754612bde73a8b65ad8743f1f6d8ddf6-Paper-Conference.pdf) 把每个变量的整段历史投影成一个 token。STAR 用共享 MLP 生成每个通道的 core 候选。对于 core 的每一维，训练按通道 softmax 概率抽一个值，推理取其概率加权均值，再把同一个 core 发回各通道与原 token 拼接。给定隐层宽度，通道交互随通道数线性增长。论文在 ETT、Traffic、Electricity、Weather、Solar、PEMS 等长序列基准评估 MSE/MAE，许多数据集的变量远多于本题。论文的平均排名不能外推到两项资金流的断崖积分。

[官方 Model 和 STAR](https://github.com/Secilia-Cxy/SOFTS/blob/f5d35fd7c3e716b6383ce6d3cc42c131e32c3c44/models/SOFTS.py) 用两个 Linear 生成候选、另两个 Linear 融合；每个 EncoderLayer 还有残差、两次 LayerNorm 和逐通道 FFN。时间头直接输出整个 horizon。开启 use_norm 后，在每个输入窗口逐变量去均值、除以总体标准差，输出端还原。forecast 不读取未来日历参数。论文主实验 L=96，采用 Adam、MSE、cosine 学习率，搜索 1–4 层和 128–512 宽度；官方训练器支持 validation early stopping。本研究直接导入锁定版本的模型，采用其中一种容量和预先固定训练轮数，按本题滚动窗口重新训练。

Gemini V1 归档的 MiniSOFTS 以 Linear(28,32) 编码历史。一个 Linear 和 GELU 生成 16 维 core，所有通道等权平均，拼接后经 Linear、GELU、dropout(0.2) 加回输入，再线性投影到 horizon。它用样本标准差做窗口归一化，没有官方 FFN 或 LayerNorm。原训练以 1 月以来的申赎周期底座 log 残差、工作日、假日、星期正弦及余弦组成六通道，同时预测六通道，采用全批量 L1、AdamW、120 轮、lr=.005、weight_decay=.02。最后把前两通道截到 ±0.4，取指数并乘周期底座；原 V1 再和其他三个成员等权集成及校准。

本研究 GPU 重训直接调用归档 MiniSOFTS 类和上述训练参数。为遵守样本预测起点，复用 Stage 5.2 的 periodic_windows 为每个训练样本重估周期底座。历史四个日历通道只进入编码端，标签可以包含对应日期的日历。重训结果保留为独立模型，未叠加 V1 事后日历调整。另从 Stage 5.2 已发布记录读取原有、已校准的 MiniSOFTS 单成员作为固定对照。

## 实验协议

- 四个自然月加七个 30 天滚动窗，每个候选每折独立训练 42、1024、2024 三个 seed。三个预测等权平均后计分。只用截至 2014-07-31 已结束的三个自然月及两个滚动窗，先各自在组内等折平均 cliff，再对两组等权平均，选一个完整模型。8 月两项留出重叠，不能视作独立重复。
- 官方对照使用完整历史、96 天输入、128/64 隐层与 core、两层、batch=32、20 轮、Adam(.0003) + cosine + MSE。轻量对照复用同一份官方 STAR，一层、28 天输入、16/8 宽度、FFN 为宽度的两倍、dropout=.1，以全批量 AdamW(.003)、weight decay=.02 和 L1 训练 32 轮。有限宽度搜索仅比较 16 和 32。由于输入长度、损失和预算同时变化，官方与轻量的差距不能单独归因于容量。
- 轻量消融链依次比较完整历史和近 120 天，屏蔽和开放未来日历，总额和大小额分群，赎回总额和消费/转出，随后分别试加历史金融通道、关闭跨通道交互、加宽编码器。日历通过共享线性头逐日修正各目标的标准化输出，屏蔽组保留相同参数。交互关闭时将每条通道独立送入同一 STAR，参数量相同。
- 申赎金额从原始流水求和。从某用户首次单日赎回达到 500 万分当天起归入大额组，过去的交易保留原归属。因此历史样本不会提前知道未来某用户将进入大额组。每日两群的金额之和逐项核对原始总额。这个动态分群与 Chronos-2 在各折截止日回溯划分的定义有所差异。消费和转出分量各自预测、截为非负后相加。金融变量为历史七日年化、隔夜和一周 Shibor，只允许向前填充，首条观测前补零，不监督金融目标。
- 每个历史输入窗口单独计算均值与标准差，标准化金额标签及逆变换均复用该输入窗口统计量。官方和轻量的损失因此按样本历史波动缩放。训练标签最晚到折截止日，最后一个无标签起点只做推理。未来特征只使用项目已知日历。历史长度指训练可用天数，lookback 指单个输入窗口天数。
- 所有实验是离线回测。GPU event 记录单次训练至推理的设备时间区间（含等待调度的间隔），同步 wall time 另记。显存为 PyTorch peak allocated，不含驱动及其他进程。断点粒度为折、配置、seed，写入临时文件后原子替换。相同源码、输入及环境指纹复用已完成预测，中断的单次训练重跑。

## 复现与产物

从项目根目录运行。需要本地 `Purchase Redemption Data` 下的交易流水、两张金融表及提交样例，以及 `tianchi_fund_flow_archive/02_v1_v2_algorithms_and_code/tianchi_fund_flow_pipeline_v1.py`。仓库不分发这份归档和原始数据。复用 D 盘 GPU 解释器、Stage 6.1 非 PyTorch 依赖目录及项目 .venv 的 LightGBM/CatBoost。实测 Python 3.13.5、torch 2.8.0+cu128、numpy 2.2.6、pandas 2.2.3、lightgbm 4.6.0、catboost 1.2.8。仅首次需要 clone；如 Stage 6.1 依赖存放在 `data/cache/stage61-deps`，将下面的 PYTHONPATH 指向该目录。可用以下探针先确认 torch 实际来自 GPU 环境。

```powershell
git clone https://github.com/Secilia-Cxy/SOFTS.git .venv/official-softs
git -C .venv/official-softs checkout f5d35fd7c3e716b6383ce6d3cc42c131e32c3c44
$env:PYTHONPATH=(Resolve-Path .venv/stage61-deps).Path
D:/ML/gpu-env/Scripts/python -c "import torch; print(torch.__file__, torch.__version__, torch.cuda.is_available())"
D:/ML/gpu-env/Scripts/python -c "import site,runpy;site.addsitedir('.venv/Lib/site-packages');runpy.run_module('experiments.softs',run_name='__main__')"
```

[逐日预测](../results/metrics/softs/daily_predictions.csv)含三个 seed、等权预测与真值。[逐折指标](../results/metrics/softs/fold_metrics.csv)、[同折同 seed 消融差](../results/metrics/softs/ablation.csv)、[汇总](../results/metrics/softs/summary.csv)、[逐轮训练日志](../results/metrics/softs/training.jsonl)、[配置和指纹](../results/metrics/softs/best_config.json)及[9 月预测](../results/submissions/softs/best.csv)可分别核对。

## 新缓存全量复跑核对

初版以文件名作键，两个 softs.py 只留下一个摘要。修复后以相对仓库根目录的路径作键，另计入缓存函数、选窗评分、Gemini 加载器、业务列定义及提交写出等源码。官方代码锁定到上文的 commit，启动时检查 models 和 layers 无已跟踪修改。新签名见 best_config.json 的 cache_signature。同一条复现命令使用 data/cache/softs/<签名> 断点；配置或指纹变化时写入独立目录。回归测试分别改动两个同名文件和一个依赖，校验旧断点只在输入未改时命中。

最终签名 `90eea523cbbf8ba83a31b786b491238b75488083b8c14c37f0a516e88aa9ac99` 下从空目录训练 11 × 11 × 3 次，并为 9 月候选训练 3 次。最终 366 条日志的 CUDA event 合计 134.62 秒，同步 wall time 合计 134.83 秒，峰值已分配显存 22.19 MiB，仅统计这一轮。与初版 Git 提交按模型、折、seed 和日期对齐后结果如下。

| 核对项 | 结果 |
|---|---|
| 13,320 条原逐日记录（每配置含三 seed 与平均预测） | 9 个配置逐值相同。官方模型 1,332 行有差异，申购 / 赎回最大绝对差 7,822.00 / 10,596.33 分。所有真值相同。 |
| 506 条原逐折记录（含固定对照） | 462 条相同；差异仅见官方模型的 44 条，综合 cliff 最大绝对差 0.001259，成熟窗开发分由 89.358688 变为 89.358793。原 7 组消融逐折差值均相同。 |
| 9 月文件 | 原有日历分群 SHA256 为 `6f10605ed1733c308a704eaf709132c277303434f2a9b461ffcabf1519fd6e51`，新入选的无日历分群为 `8547aeab92d372034541d22147ceaaf490ddf5be2a644ea565606e14258944cd`。两份文件来自不同配置。 |

固定 seed 的官方 GPU 重训未达到逐位复现，本次没有定位具体产生差异的算子。缓存回放和清空缓存后的重新训练是两种不同验证。

## 测试覆盖与环境

- 本地 GPU 环境实际执行了模型训练和预测。用相同解释器运行 `tests/test_softs.py` 共 7 项通过：截止日扰动、样本内标准化、分群历史不回写、已发布产物重算、三种缓存失效情形。这些 pytest 断言本身在 CPU 上执行。
- 本地项目环境用 `$env:MPLBACKEND='Agg'` 和 `.venv/Scripts/python -m pytest -q -rs` 运行全量测试。要复现 GPU 环境专项测试，沿用上文 PYTHONPATH，执行 `D:/ML/gpu-env/Scripts/python -c "import site;site.addsitedir('.venv/Lib/site-packages');import pytest;raise SystemExit(pytest.main(['tests/test_softs.py','-q','-rs']))"`。
- 初版 [GitHub Linux 日志](https://github.com/wonder37-debug/fund-flow-forecast/actions/runs/46653508534/job/142663686138) 为 247 passed、2 skipped。初版 SOFTS 文件在收集时因缺少 torch 整模块跳过。修复后的 Linux CI 只安装 requirements-stage3.txt，在独立步骤中运行已发布预测与选型重算、三个缓存测试；其余步骤通过 -rs 输出跳过原因。三个使用 SOFTS 模块的测试在缺少 torch 时逐项跳过。CI 无竞赛流水、私有归档和 GPU，不承担训练复现。
