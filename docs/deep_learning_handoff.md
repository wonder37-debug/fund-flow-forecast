# 深度学习专项交接

本阶段冻结 Mech1，天池测评 156.8797。深度学习专项可直接复用已归档的同窗对照、训练入口和 GPU 断点。历史报告中的“最高分方案”指当时的模型。归档融合模型 的特殊日期局部修正仍是单独研究线。[当前成绩台账](../results/submissions/online_submissions.json)

## 从流水到训练样本

约 284 万条用户日记录聚合后，只有 427 个自然日。全量用户数增加了截面信息，却没有增加独立的月份。以预测起点为单位划分训练、验证和测试，同一起点的所有用户群一起移动。L1 是用户日流水，L2 是分群日汇总，L3 是全体用户日汇总。金额单位为分；按目标独立核对缺失值。申购正金额用户含只有收益入账的人；渠道建模应按该渠道金额大于零重新计算人数。[数据字典](data_dictionary.md) · [数据管道](../src/data/pipeline.py)

| 可复用输入 | 使用边界和证据 |
| --- | --- |
| 原始 Chuanyu 24 维申购、19 维赎回 | 保留原始窗口、星期、工作日距离、假期位置、周期率和 OLS 对照。优先保住申购逐日形状；缩短特征或改用 Ridge 未产生稳定线上收益。[实现](../src/models/chuanyu_reconstructed.py) |
| 因果周期率、lag、滚动量、趋势 | 训练行的输入冻结在其历史起点。#24 用月初样本与对应历史标签训练，比较了原始、clean、Stage 3 与组合特征。LightGBM 25% 申购混合线上 148.4489。[受控实验](chuanyu_model_transfer.md) |
| 申购、赎回渠道与用户状态 | 人数 × 金额、期初余额 × 周转率可作独立输入或辅助目标。月末留出中转入更适合人数分解，转出更适合余额分解；两侧局部残差均未晋级。实际未来人数、流水和余额只用于评估。[逐期数据](channel_turnover_holdouts.md) |
| 日历与外生变量 | 未来日历仅使用当时已公布的信息。收益率、利率、用户分群和归一化统计都截到起报日前。Stage 6.1 加历史金融指标有局部收益，人均化退步。[特征与消融](stage61_experiments.md) |

## 已有实现与真实表现

| 路线 | 可复用部分与边界 |
| --- | --- |
| NLinear、MiniSOFTS 与 Stage 5.2 | 与 CatBoost、LightGBM amount 的四成员组合提供历史赎回对照；申购校准乘数不作用于赎回。历史私有 四模型融合 归档依赖见 Stage 3.5。[成员生成](../experiments/stage52_members.py) · [组合回放](../experiments/stage52_hybrid.py) |
| iTransformer | 周期底座、残差学习、跨目标和多 seed 对照。三 seed 的成熟代理比底座高 2.40，申购与赎回增益方向相反，线上仅 125.5343。[实现](../src/models/itransformer.py) · [复现及消融](itransformer_experiments.md) |
| SOFTS | 分群、未来日历遮蔽、确定性缓存和逐 seed 预测。两份不同 文件一致性 的分群文件线上同为 97.0927；离线分群收益不足以替换最高分方案。[实现](../src/models/softs.py) · [环境和对照](softs_experiments.md) |
| Global TFT | PyTorch 点预测变体，联合训练各群，支持金额加权和统计残差。旧分群的活跃天数中位数饱和，导致空群。修复分群、调整损失并五 seed 复训后，成熟分仍低于统计锚。先核对群大小、总量偏差和每折梯度更新数。[实现](../src/models/global_tft.py) · [诊断与复训](global_tft_followup.md) |
| Chronos-2 / TabPFN-TS | 已有推理和逐折缓存。Chronos-2 实测 99.1412，TabPFN-TS 实测 112.2319；保留统计底座作为独立对照。[Chronos-2](chronos2_experiments.md) · [TabPFN-TS](stage61_experiments.md) |
| 用户级与多尺度 | 用户级 Tweedie 和微观—宏观协同实现可提供分渠道预测及聚合误差诊断。25% Tweedie 混合线上 139.0858。[用户级](stage8_user_level_experiments.md) · [微观—宏观](stage81_micro_macro_experiments.md) |

## 环境与启动顺序

历史训练使用 Windows、CPython 3.13.5、RTX 4070 Laptop GPU；Global TFT 的独立环境为 PyTorch 2.8.0+cu128，CPU 项目环境使用 NumPy 2.2.6、pandas 2.2.3。先在目标机器探测 CUDA。项目根目录为工作目录，模型权重、训练缓存、用户流水保留在本地。运行历史训练命令会写入各自的实验输出，复训请使用独立 checkout。收尾阶段仅复现最高分方案与运行测试，没有重训神经网络。

```powershell
D:/ML/gpu-env/Scripts/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.venv/Scripts/python -m experiments.verify_mech1
```

原始 TFT 入口为 `./experiments/global_tft.ps1`，后续诊断、选轮和复训为 `./experiments/global_tft_followup.ps1`。脚本中 GPU 解释器路径需要匹配本机。TFT 检查点在 `data/cache/global_tft`，后续研究在其 `followup` 子目录，保留 seed、折和配置签名。TabPFN-TS 需要历史回归 checkpoint，具体权重路径、验证及专属依赖见上表；SOFTS 还需对应的官方源代码。[TFT 环境与恢复细节](global_tft_experiments.md)

## 如何判断下一轮是否值得提交

用相同日期、相同训练截止日的最高分方案对应列比较，记录申购、赎回的逐日预测、偏差、超过 30% 相对误差的天数、各月最坏表现和多 seed 差异。区分四个自然月、七个高度重叠的周窗，以及后来新增的偏移窗。8 月已被反复诊断；历史数据上的新增起点也属于回顾性验证。线上只有总分，不能把多日改动的损失精确归给某天。优先复用已有的失败对照来检验方案是否真的能区分优劣。[验证协议](evaluation_protocol.md) · [线上反转诊断](online_reversal_audit.md)
