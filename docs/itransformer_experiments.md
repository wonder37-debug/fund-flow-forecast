# Stage 6.5：iTransformer 独立模型研究实验报告（含多种子与匹配对照修复）

## 1. 研究目标、验证口径与实验边界

本阶段基于最新 `main`（已合并 PR #9 Chronos-2、PR #10 TabPFN-TS、PR #11 CI/PRReg，并纳入 PR #12 SOFTS 11 折基准与天池测评成绩），对 **iTransformer**（Liu et al., *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*, [ICLR 2024 / arXiv:2310.06625](https://arxiv.org/abs/2310.06625)，官方实现 [thuml/iTransformer](https://github.com/thuml/iTransformer)）开展独立模型研究，并在首轮实验基础上完成了**多随机种子验证（42、1024、2024）**与**保留日历交互的关闭跨目标 Attention 匹配对照**。

核心口径与边界：
- **真实训练与可复现**：基于 PyTorch（CPU）在余额宝真实原始数据（`2013-07-01` 至 `2014-08-31`）上逐折点位训练，完整记录每折参数量、有效训练样本数、末轮 loss 与 CPU 耗时（`results/metrics/itransformer/train_log.csv` 及 `multiseed_fold_metrics.csv`）。
- **有效训练样本数精确口径**：
  - 平稳期窗口（`history_window="stable"`, `>= 2014-03-01`）：在 11 折回测中，每折有效滑动训练样本数为 **`6 ~ 97` 条**（`month_2014-05` 仅 `6` 条、`month_2014-06` 为 `35` 条、`month_2014-07` 为 `64` 条、`month_2014-08` 为 `95` 条、7 个滚动周折为 `55 ~ 97` 条，11 折均值 `66.5` 条）；仅在 9 月部署预测（截断至 `2014-08-31`）时达到 **`127` 条**。
  - 全量历史窗口（`history_window="all"`）：11 折回测中每折为 **`246 ~ 340` 条**，9 月部署预测为 **`370` 条**。
- **成熟窗口选型权重口径（`development_scores`）**：11 折中包含 **5 个结束日期 `<= 2014-07-31` 的成熟窗口**——3 个自然月折（`month_2014-05/06/07`）与 2 个滚动周折（`weekly_2014-06-21/28`）。选型分按家族等权计算：
  $$\text{selection\_cliff} = 0.5 \times \overline{\text{cliff}}_{\text{3个成熟月折}} + 0.5 \times \overline{\text{cliff}}_{\text{2个成熟周折}}$$
  即每个成熟月折占 **`16.67%`**，每个成熟周折占 **`25.0%`**（而非 5 折简单平均）；8 月（`month_2014-08` 与 `weekly_2014-08-02`）严格作为 holdout，不参与选型。
- **不做跨模型集成**：所有神经候选均为单一独立 iTransformer 架构（多种子平均仅对同一模型配置的 `seed=42/1024/2024` 预测取均值，不跨模型或分目标混拼）。
- **独立依赖与 CI 测试说明**：Stage 6.5 使用完全独立的 `requirements-itransformer.txt`（不依赖或改动 `requirements-stage3.txt`），与实际运行环境（`torch 2.15.0+cpu`、`numpy 2.1.3`、`pandas 2.2.3`、`scipy 1.15.2`、`scikit-learn 1.9.1`、`statsmodels 0.15.0`）保持一致。GitHub Actions CI（`Pytest (Linux)`）仅安装核心无 `torch` 依赖，因此 `tests/test_itransformer.py` 中的 PyTorch 训练与掩码扰动测试在 CI 中通过 `@pytest.mark.skipif(not HAS_TORCH, ...)` **被跳过**，CI 仅运行无 `torch` 的防泄漏与产物一致性测试；全部 12 项（含 PyTorch 训练与 `no_cross_target` 扰动测试）均已在本地 PyTorch 环境中完整跑通。

---

## 2. 官方实现与小样本改进的精确差异

复核 [thuml/iTransformer/model/iTransformer.py](https://github.com/thuml/iTransformer/blob/main/model/iTransformer.py) 后，需明确区分**官方原仓配置**与本项目 **`m1_official_base`（面向 30 天预测窗口适配的官方架构基线）** 的具体差异：

| 维度 | 官方仓库 `thuml/iTransformer` 默认设定 | 本项目 `m1_official_base`（官方架构适配基线） | 小样本轻量化与残差版（`m2_light_base` / `a4_resid_*`） |
| :--- | :--- | :--- | :--- |
| 倒置范式与 `use_norm` | 逐样本 Non-stationary 归一化 + `Linear(L, d_model)` 倒置 token + Encoder-only + `Linear(d_model, S)` | **保留核心倒置范式与 `use_norm=True`** | 同左；并在 `a4_resid_periodic_nonorm` 中关闭 `use_norm` |
| Encoder 细节与容量 | `Conv1d(kernel_size=1)` FFN + `ReLU`/`GELU`，常见默认 `d_model=512, d_ff=2048, n_heads=8, e_layers=2~4, seq_len=96` | `nn.MultiheadAttention` + `nn.Linear` FFN (`GELU`) + `final_norm`；因单折最短序列仅 ~300 天且 `H=30`，适配为 `d_model=128, d_ff=256, n_heads=4, e_layers=2, L=28`（`272,927` 参数） | 压缩为 `d_model=32, d_ff=64, n_heads=2, e_layers=1`（`10,559`–`11,583` 参数） |
| 时间特征与协变量 | `DataEmbedding_inverted` 将历史 `x_mark_enc` 拼入 token | 无 `x_mark_enc`（仅目标变量，全历史 `all`） | 过去业务/金融特征走 `Linear(L, d_model)`，未来已知日历走 `Linear(S, d_model)` 拼入 token |
| 优化器与训练 | `Adam(lr=1e-4)`、`batch_size=32`、`epochs=10` + EarlyStopping | `AdamW(lr=1e-3, wd=1e-4)` + CosineAnnealing、`batch_size=16`、`epochs=35`（无验证集早停，避免切分损失本就稀缺的训练样本） | `AdamW(lr=3e-3, wd=1e-2)` + CosineAnnealing、`epochs=35` |
| Attention 对照机制 | — | 全连接跨变量注意力（`attention_mode="full"`） | 区分两种精确同参数掩码：<br>1. `attention_mode="no_cross_target"`：**目标 token 仅关注自身 + 全部协变量 token，严格屏蔽目标间互访；协变量 token 仅互访协变量**（即使多层也无间接泄漏，保留外部日历访问）；<br>2. `attention_mode="diagonal"`：严格对角掩码（同时屏蔽目标间与目标-日历交互）。 |

---

## 3. 核心回测结果与多种子稳定性验证（42 / 1024 / 2024）

### 3.1 多随机种子验证（入选模型、纯底座、归一化对照与两类关闭 Attention 对照）

在 `seeds = [42, 1024, 2024]` 上对 5 个核心模型完成完整 11 折训练，同时报告**单 seed 表现（含均值 ± 标准差）**与**同架构 3-seed 平均预测（`seed_avg`，非跨模型集成）**：

| 模型 | Attention / Norm 设定 | 参数量 | `seed=42` 选型 | `seed=1024` 选型 | `seed=2024` 选型 | 单 seed 选型均值 ± std | **3-seed 平均预测选型分** | `seed_avg` 选型申购 / 赎回 | `seed_avg` 8月 Holdout | `seed_avg` 4月均值 | `seed_avg` 7周滚动 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: |
| `base_periodic_only` | 纯周期统计底座（确定性） | 0 | 144.40 | 144.40 | 144.40 | 144.40 ± 0.00 | 144.40 | 142.80 / 145.70 | 148.33 | 140.78 | 147.59 |
| **`a4_resid_periodic_nonorm_no_cross_target`** | **`use_norm=False`, `no_cross_target`（保留日历）** | **11,583** | **143.87** | **142.91** | **145.13** | **143.97 ± 1.11** | **146.80** | **178.24 / 121.07** | **153.32** | **141.43** | **154.17** |
| `a4_resid_periodic_nonorm` | `use_norm=False`, `full`（含跨目标+日历） | 11,583 | 143.40 | 143.05 | 144.55 | 143.67 ± 0.79 | 146.72 | 178.21 / 120.96 | 153.26 | 141.30 | 154.10 |
| `a4_resid_periodic_nonorm_diag` | `use_norm=False`, `diagonal`（屏蔽跨目标+日历） | 11,583 | 130.67 | 133.28 | 135.40 | 133.12 ± 2.37 | 142.81 | 175.97 / 115.68 | 154.15 | 140.58 | 147.08 |
| `a4_resid_periodic` | `use_norm=True`, `full`（开启归一化对照） | 11,583 | 113.61 | 117.79 | 106.66 | 112.69 ± 5.62 | 112.69 | 145.76 / 85.63 | 134.96 | 116.93 | 130.48 |

**多种子稳定性结论**：
1. **关闭 `use_norm` 的收益极其稳定且显著**：在全部 3 个种子上，`a4_resid_periodic_nonorm` 相对 `a4_resid_periodic` 分别提升 `+29.79`（42）、`+25.26`（1024）、`+37.89`（2024），单 seed 均分提升 **`+30.98`**（且种子间标准差从 `5.62` 骤降至 `0.79`），3-seed 平均预测提升 **`+34.03`**（`112.69 -> 146.72`）。
2. **解耦“跨目标交互”与“外部日历访问”后的精确结论**：
   - 对比 `no_cross_target` 与 `diagonal`（均 `11,583` 参数）：当通过严格对角掩码同时阻断目标对未来日历 token 的访问时，单 seed 选型均值暴跌 **`-10.85`**（`143.97 -> 133.12`），3-seed 平均预测下降 **`-3.99`**（`146.80 -> 142.81`）。这证明**旧版 `diagonal` 掩码确实混淆了跨目标交互与外部日历信息**——Attention 访问外部日历协变量本身带来显著正向贡献。
   - 对比 `no_cross_target` 与 `full`（均 `11,583` 参数，且**对外部日历 token 具有完全相同的可访问性**）：仅关闭 `purchase <-> redeem` 跨目标 Attention 后，3 个种子分别变化 `+0.47`（42）、`-0.14`（1024）、`+0.58`（2024），单 seed 均分 **`+0.30`**（`143.97` vs `143.67`，在 1 个标准差内），3-seed 平均预测 **`+0.08`**（`146.80` vs `146.72`）。因此，**跨目标 Attention 在当前 2 目标小样本残差任务上既未提供稳定正增益，关闭它也没有显著超额收益，基本呈中性偏微弱正向（方差略降）**。
3. **相对纯统计底座的真实增量**：单 seed 条件下 `a4_resid_periodic_nonorm_no_cross_target`（`143.97 ± 1.11`）与 `base_periodic_only`（`144.40`）基本持平；对同一架构取 3-seed 平均消除初始化方差后，`seed_avg` 达到 **`146.80`**，在成熟选型分（`+2.40`）、8 月 Holdout（`+4.99`）、4 月均值（`+0.65`）与 7 周滚动均值（`+6.58`）四项指标上**全部超越纯周期底座**（内部仍呈现申购 `+35.44`、赎回 `-24.63` 的分化）。

### 3.2 与全部固定对照的 11 折对比（含修复前后对照）

| 模型 / 固定对照 | 类别 | 参数量 | 11折CPU耗时(s) | 成熟选型分 (`<=07-31`) | 8月 Holdout (`month_08`) | 4月均值 | 7周滚动均值 | 已知天池测评分 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `ref_chronos2` | 固定对照 (PR #9) | — | — | 170.42 | 163.07 | 162.01 | 170.70 | **99.1412** |
| `ref_stage52_hybrid` | 固定对照 (Stage 5.2) | — | — | 152.56 | **169.36** | **152.57** | 157.61 | **141.0157**（最高） |
| `ref_tabpfn_ts` | 固定对照 (PR #10) | — | — | 152.29 | 148.24 | 147.50 | 151.96 | **112.2319** |
| `ref_ci_prreg` | 固定对照 (PR #11) | — | — | 149.10 | 148.71 | 143.53 | 138.70 | **104.7471** |
| **`a4_resid_periodic_nonorm_no_cross_target` (3-seed avg)** | **修复后入选独立模型** | **11,583** | **19.34** | **146.80** | **153.32** | **141.43** | **154.17** | 待评估 |
| `a4_resid_periodic_nonorm` (3-seed avg) | 同架构全 Attention 3-seed | 11,583 | 20.58 | 146.72 | 153.26 | 141.30 | 154.10 | — |
| `base_periodic_only` | **纯周期统计底座** | 0 | 0.00 | 144.40 | 148.33 | 140.78 | 147.59 | 未提交 |
| `a4_resid_periodic_nonorm_no_cross_target` (seed=42) | 修复后最优单 seed | 11,583 | 6.59 | 143.87 | 155.93 | 139.00 | 152.10 | — |
| `a4_resid_periodic_nonorm` (seed=42，修复前入选) | 修复前单 seed 快照 | 11,583 | 7.32 | 143.40 | 155.97 | 138.31 | 152.15 | — |
| `ref_four_model_ensemble` | 固定对照 (V1) | — | — | 140.71 | 167.74 | 145.12 | 150.75 | **140.6838** |
| `ref_reference_repair` | 固定对照 (PR #8) | — | — | 140.43 | 161.39 | 145.60 | 145.66 | 未单独提交 |
| `ref_softs` | 固定对照 (PR #12) | — | — | 138.07 | 151.86 | 132.28 | 131.14 | **97.0927** |
| `base_champion_only` | **纯 Champion 底座** | 0 | 0.00 | 137.81 | 146.43 | 137.80 | 135.97 | 未提交 |
| `ref_champion_orig` | 固定对照 (Champion) | — | — | 134.04 | 152.28 | 135.52 | 139.07 | 未提交 |
| `m3_light_no_attn` | 轻量化关闭 Attention（无日历） | 10,559 | 4.75 | 130.26 | 150.89 | 127.62 | 140.17 | — |
| `m2_light_base` | 轻量化直接预测基线 | 10,559 | 4.99 | 125.09 | 155.03 | 129.12 | 138.02 | — |
| `m1_official_base` | 官方架构适配基线 | 272,927 | 49.68 | 101.94 | 156.57 | 128.99 | 116.67 | — |

---

## 4. 配对消融与组合对照明细（`seed=42`，明确区分单因素与组合变动）

下表摘自 `results/metrics/itransformer/ablation.csv`，并**显式标注哪些属于严格单因素消融、哪些属于组合/打包对照**：

| 消融类型 | 变体名 | 父对照 | 变动因素 | 参数量变化 | Δ 选型分 | Δ 8月 Holdout | Δ 4月均值 | Δ 7周滚动 |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **组合基线对照** | `m2_light_base` | `m1_official_base` | 容量+正则+学习率+平稳期（打包） | `272,927 -> 10,559` | **+23.15** | -1.54 | +0.14 | **+21.34** |
| **严格单因素** | `a1_win_all` | `m2_light_base` | 仅 `history_window: stable -> all` | 不变 (`10,559`) | **-22.14** | -10.41 | -7.60 | -12.27 |
| **严格单因素** | `a1_win_recent120` | `m2_light_base` | 仅 `history_window: stable -> recent120` | 不变 (`10,559`) | +4.56 | +0.29 | +4.14 | -15.14 |
| **严格单因素** | `a2_cov_cal` | `m2_light_base` | 仅 `use_calendar: False -> True` | `+1,024` | -0.55 | +2.93 | -1.83 | -4.68 |
| **严格单因素** | `a2_cov_cal_biz` | `a2_cov_cal` | 仅 `use_business: False -> True` | 不变 (`11,583`) | -0.57 | -7.72 | -2.23 | +5.51 |
| **严格单因素** | `a2_cov_cal_macro` | `a2_cov_cal` | 仅 `use_macro: False -> True` | 不变 (`11,583`) | +2.73 | -7.27 | -1.51 | +3.01 |
| **严格单因素** | `a2_cov_cal_biz_macro` | `a2_cov_cal_biz` | 仅 `use_macro: False -> True` | 不变 (`11,583`) | +2.07 | +2.40 | +0.76 | +2.48 |
| **严格单因素** | `a3_decomp_split` | `a2_cov_cal` | 仅 `mode: multivariate -> split_redeem` | 不变 (`11,583`) | +1.40 | +1.21 | +0.35 | +5.54 |
| **严格单因素** | `a3_decomp_grouped` | `a2_cov_cal` | 仅 `grouped: False -> True` | `11,583 -> 23,166` | -2.44 | -3.94 | -1.53 | -0.72 |
| **严格单因素** | `a3_decomp_grouped_split` | `a3_decomp_grouped` | 仅 `mode: multivariate -> split_redeem` | 不变 (`23,166`) | +1.32 | +7.08 | +1.39 | +8.45 |
| **残差 vs 纯底座** | `a4_resid_periodic` | `base_periodic_only` | 加入 `use_norm=True` 神经残差 | `0 -> 11,583` | -30.79 | -11.85 | -21.91 | -18.40 |
| **严格单因素** | **`a4_resid_periodic_nonorm`** | `a4_resid_periodic` | **仅 `use_norm: True -> False`** | **不变 (`11,583`)** | **+29.79** | **+19.49** | **+19.43** | **+22.96** |
| **严格单因素（匹配）** | **`a4_resid_periodic_nonorm_no_cross_target`** | `a4_resid_periodic_nonorm` | **仅 `attention_mode: full -> no_cross_target`** | **不变 (`11,583`)** | **+0.47** | **-0.04** | **+0.69** | **-0.05** |
| **严格单因素（对角）** | `a4_resid_periodic_nonorm_diag` | `a4_resid_periodic_nonorm` | 仅 `attention_mode: full -> diagonal`（同时阻断日历） | 不变 (`11,583`) | **-12.73** | -0.25 | -5.83 | -13.05 |
| **严格单因素（无日历）** | `m3_light_no_attn` | `m2_light_base` | 仅 `use_attention: True -> False`（无协变量） | 不变 (`10,559`) | +5.18 | -4.15 | -1.51 | +2.15 |
| **残差 vs 纯底座** | `a4_resid_champion` | `base_champion_only` | 加入 `use_norm=True` 神经残差 | `0 -> 11,583` | -31.52 | +1.98 | -23.25 | -11.17 |
| **组合分解对照** | `a4_resid_periodic_grouped_split` | `a4_resid_periodic` | `grouped` + `split_redeem`（打包） | `11,583 -> 23,166` | +10.15 | +13.16 | +6.63 | +6.54 |
| **容量打包对照** | `a5_cap_small` / `a5_cap_large` | `a4_resid_periodic` | `(d_model, d_ff, n_heads, e_layers)` 容量档位 | `3,759` / `72,991` | +4.98 / -2.90 | -6.75 / -8.24 | +1.01 / -5.08 | +1.13 / -5.21 |
| **正则打包对照** | `a5_reg_low` / `a5_reg_high` | `a4_resid_periodic` | `(dropout, weight_decay)` 正则档位 | 不变 (`11,583`) | +0.81 / -2.25 | +4.51 / -2.94 | +0.26 / -2.95 | +0.48 / -0.32 |
| **严格单因素** | `a5_loss_huber` | `a4_resid_periodic` | 仅 `loss: mse -> huber` | 不变 (`11,583`) | +0.34 | +3.34 | +0.88 | +0.92 |
| **增强打包对照** | `a6_enhanced` | `a4_resid_periodic` | 业务+宏观+拆分+正则+Huber（打包） | 不变 (`11,583`) | +3.12 | -6.72 | +1.46 | +3.78 |

---

## 5. 结合 14 个天池测评成绩的 2014 年 9 月预测深度审查

| 模型 / 锚点 | 已知线上分 | 9月申购均值 (亿) | 相对 Stage 5.2 | 9月赎回均值 (亿) | 相对 Stage 5.2 | 9月累计净申购 (亿) | `09-08` 中秋周一 P 偏差 | `09-28` 调休周日 R 偏差 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stage 5.2 Hybrid` | **141.0157** | 2.523 | 0.00% | 2.624 | 0.00% | -3.04 | 0.0% | 0.0% |
| `TabPFN-TS` | **112.2319** | 2.485 | -1.53% | 2.912 | +10.97% | -12.83 | — | -17.1% |
| `CI/PRReg Best` | **104.7471** | 2.345 | -7.05% | 2.614 | -0.41% | -8.06 | — | +30.1% |
| `Chronos-2 Best` | **99.1412** | 2.373 | -5.96% | 3.173 | +20.90% | -24.00 | — | -10.5% |
| `base_periodic_only` | 未提交 | 2.752 | +9.08% | 2.644 | +0.76% | +3.24 | +35.1% | -29.7% |
| 修复前 `best_pre_fix_seed42.csv` (`nonorm`, s42) | — | 2.673 | +5.92% | 2.544 | -3.07% | +3.86 | +33.4% | -33.9% |
| **`itransformer/best.csv`**（修复后 `no_cross_target`, 3-seed avg） | **待评估** | **2.671** | **+5.87%** | **2.524** | **-3.84%** | **+4.43** | **+32.9%** | **-34.7%** |
| `a4_resid_periodic` (`use_norm=True`, 3-seed avg) | — | 2.854 | +13.10% | 2.848 | +8.53% | +0.16 | +41.9% | -26.6% |
| `a4_resid_periodic_nonorm_diag` (3-seed avg) | — | 2.789 | +10.55% | 2.635 | +0.38% | +4.65 | +38.6% | -34.0% |

核心风险与决策判断：
- **修复前后 9 月预测高度一致**：新入选的 `a4_resid_periodic_nonorm_no_cross_target (3-seed avg)` 与修复前 `best_pre_fix_seed42.csv` 的整体水平几乎完全一致（`P 2.671亿` vs `2.673亿`，`R 2.524亿` vs `2.544亿`），同时显著规避了开启 `use_norm=True` 带来的整体上漂（`P +13.1% / R +8.5%`）以及 `Chronos-2`、`TabPFN-TS` 受 8 月末最后 7 天 `+21.2%` 赎回脉冲污染导致的赎回大幅高估。
- **保留的三大风险点**：(1) `09-08` 中秋周一申购偏高 **`+32.9%`**（继承周期底座对非周末法定假日折减不足）；(2) `09-28` 国庆前调休周日赎回偏低 **`-34.7%`**；(3) 累计净申购 `+4.43 亿` 与 `Stage 5.2` 净流出 `-3.04 亿` 方向相反。
- **提交建议**：`results/submissions/itransformer/best.csv` 作为独立 iTransformer 分支的最终交付，其整体水平与波形稳健性明显优于此前多组深度/基础模型，但受上述特殊日期硬悬崖风险影响，**线上主力提交仍建议保留 `Stage 5.2 (masked_p_v1_r_hybrid.csv, LB 141.0157)`**。

---

## 6. 局限性与保留的修复前后产物清单

1. **底座历史残差口径**：沿用 PR #11 口径，`causal_forward_periodic_base` 历史训练期为 14 天分块严格前向构造（前 21 天严格 `< t` 预热），与 30 天部署预测步长存在差异；`champion_consistent_base` 仍基于 `<= cutoff` 历史拟合。
2. **一键复现命令与独立锁定依赖**：
   ```bash
   # 安装独立锁定依赖（不改动 requirements-stage3.txt 等公共依赖）
   pip install -r requirements-itransformer.txt --extra-index-url https://download.pytorch.org/whl/cpu
   # 一键复现全量单 seed 消融、三 seed 验证（42/1024/2024）、逐日回测、最终选型与 9 月提交文件
   python3 -m experiments.itransformer --raw "Purchase Redemption Data"
   ```
   已实测从头运行上述单条命令（总耗时 `442.2s`）即可逐比特复现当前最终选型（`a4_resid_periodic_nonorm_no_cross_target`, `3seed_avg`, `selection_cliff=146.80`）及 `results/submissions/itransformer/best.csv`（文件标识 `1377a2c3ab28...`）。
3. **单 seed vs 多 seed 产出文件清晰区分（保留修复前后完整对照，供 Stage 7 复用）**：
   - 模型与独立锁定依赖：`src/models/itransformer.py`、`requirements-itransformer.txt`
   - 实验入口与测试：`experiments/itransformer.py`、`tests/test_itransformer.py`
   - **单 seed（`seed=42`，28 变体 + 8 固定对照）指标与逐日预测**：`results/metrics/itransformer/summary.csv`、`fold_metrics.csv`、`ablation.csv`、`train_log.csv`、`daily_backtest.csv`
   - **多 seed（`42 / 1024 / 2024` 及 `seed_avg`，5 核心模型）指标与完整逐日预测**：`results/metrics/itransformer/multiseed_summary.csv`、`multiseed_fold_metrics.csv`、`multiseed_daily_backtest.csv`（含各 seed 及 `seed_avg` 11 折逐日预测，直接供 Stage 7 分目标选型、误差分析与集成使用）、`multiseed_september.csv`
   - **最终选型与可复现元数据**：`results/metrics/itransformer/best_config.json`、`reproducibility.json`、`september_comparison.csv`、`results/submissions/itransformer/best.csv`
   - **修复前快照保留**：`results/metrics/itransformer/pre_fix_summary.csv`、`pre_fix_best_config.json`、`results/submissions/itransformer/best_pre_fix_seed42.csv`
   - 中文实验报告：`docs/itransformer_experiments.md`
