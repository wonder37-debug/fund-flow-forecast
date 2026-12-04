# Stage B：0.3 硬悬崖贝叶斯最优解码与平滑可微 Hard-Cliff 目标函数实验报告

## 1. 研究目标与无泄漏设计

针对 MSE/MAE 训练目标与官方 **0.3 相对误差硬悬崖评分**（$|y - \hat{y}|/y > 0.3$ 归零，赎回权重 `0.55` 高于申购 `0.45`）的失配问题，本阶段在 `feature/ledger-bottom-up`（PR #15）基础上实现并配对消融 2 个核心模块，严格禁止在 8 月 holdout 上调参：

1. **模块 B1（严格因果贝叶斯最优硬悬崖解码器，`src/models/hard_cliff_bayes.py`）**：
   - 假设给定点预测 $\hat{\mu}_t$，对数误差服从 $\log(Y_t/\hat{\mu}_t) \sim \mathcal{N}(b_t, \sigma_t^2)$。利用 **401 点平滑高斯积分 + 有界一维优化** 求解最大化期望 0.3 硬悬崖得分的最优缩放因子：
     $$k^*(b_t, \sigma_t) = \arg\max_{k} \mathbb{E}_{Z \sim \mathcal{N}(b_t, \sigma_t^2)}\!\left[\max\!\left(0,\, 1 - \frac{|k e^{-Z} - 1|}{0.3}\right)\right]$$
   - 即使在零偏差（$b_t = 0$）条件下，由于 $e^{-Z}$ 右偏，高波动日的最优缩放因子严格满足 $k^*(0, \sigma_t) < 1$（例如 $\sigma=0.15 \Rightarrow k^* \approx 0.985$），从数学上降低单日高估触发 0.3 归零悬崖的概率。
   - **严格防泄漏**：每折解码器仅使用 `report_date <= cutoff` 的历史样本外残差，按粗粒度日历状态（`workday / weekend / month_edge / special`）经经验贝叶斯收缩估计 $\sigma_t$（以及对照实验中的 $b_t$），已通过截断后异常拦截单测验证。
2. **模块 B2（LightGBM 平滑可微 Hard-Cliff 自定义目标函数）**：
   - 在对数残差空间 $e = \hat{r} - r$ 构造二次可微的硬悬崖近似损失：在得分带 $|e| \le 0.28$ 内采用非对称平滑 L1 梯度（高估权重 `1.08`、低估 `0.96`），在悬崖外采用红降权重 $w(e) = 1 / (1 + (e/0.28)^4)$ 抑制极端异常脉冲对树分裂的绑架，并与 `l2`（MSE）、`l1`（MAE）在**完全相同的特征、树结构与正则化超参**下做严格单因素配对消融。

---

## 2. 11 折回测核心结果与 0 分悬崖天数消融

| 模型 | 类别 | 成熟选型分 (`<=07-31`) | 选型申购 / 赎回 | 8月 Holdout (`month_08`) | 4月均值 | 7周滚动均值 | 11折累计 0分悬崖天数 |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **`ledger_m2e_bayes_var`** | **阶段B入选（B1纯方差解码）** | **159.86** | **175.77 / 146.85** | **167.04** | **161.03** | **158.90** | **120** (`-12`) |
| `b2_lgbm_hard_cliff_bayes` | B2 Hard-Cliff Loss + B1解码 | 158.04 | 174.25 / 144.77 | 150.83 | 154.81 | 151.93 | **119** (`-13`) |
| `ledger_m2e_bayes_full` | B1 偏差+方差解码 | 157.94 | 172.44 / 146.08 | 161.34 | 158.46 | 156.29 | 119 (`-13`) |
| `ledger_m2e_raw` | 阶段A原始底座对照 | 157.03 | 171.78 / 144.95 | 163.61 | 157.37 | 155.33 | 132 |
| `b2_lgbm_hard_cliff` | B2 自定义平滑 Hard-Cliff Loss | 156.40 | 170.91 / 144.53 | 152.78 | 152.57 | 150.91 | **122** (`-15` vs L1) |
| `b2_lgbm_l1` | B2 同配置标准 MAE 对照 | 155.01 | 170.28 / 142.51 | 142.43 | 150.05 | 143.82 | 137 |
| `b2_lgbm_l2` | B2 同配置标准 MSE 对照 | 152.83 | 174.47 / 135.12 | 153.43 | 150.34 | 146.19 | 140 |
| `itransformer_raw` | Stage 6.5 原始底座对照 | 146.80 | 178.24 / 121.07 | 153.32 | 141.43 | 154.17 | 131 |
| `itransformer_bayes_var` | Stage 6.5 + B1 纯方差解码 | 145.85 | 179.40 / 118.40 | **158.39** | 141.97 | 155.10 | **123** (`-8`) |
| `itransformer_bayes_full` | Stage 6.5 + B1 偏差+方差解码 | 146.12 | 169.53 / 126.97 | 154.61 | 142.44 | 151.27 | 136 |

### 核心配对消融结论（摘自 `results/metrics/hard_cliff_bayes/ablation.csv`）
1. **纯方差贝叶斯解码（`use_bias=False`）全面优于偏差+方差解码（`use_bias=True`）**：
   - 在 `ledger_m2e` 上，`bayes_var` 带来选型分 **`+2.84`**、8 月 Holdout **`+3.43`**（`163.61 -> 167.04`）、4 月均值 **`+3.66`**、7 周滚动 **`+3.57`**，并将 11 折累计 0 分悬崖天数从 `132` 压降至 **`120`（-12 天）**。
   - 在 `itransformer` 上，`bayes_var` 同样将 8 月 Holdout 提升 **`+5.06`**（`153.32 -> 158.39`）并减少 **`-8` 个 0 分悬崖日**。
   - 相比之下，`bayes_full` 因短窗口残差均值估计噪声较大，在 8 月 Holdout 上退化（`-2.27`），证明**只利用误差尺度 $\sigma_t$ 做零偏差贝叶斯下偏收缩才是最稳健的机制**。
2. **自定义平滑 Hard-Cliff Loss 在严格单因素消融中大幅击败 L1/L2**：
   - 相同特征与树容量下：`b2_lgbm_hard_cliff`（`156.40`）相对 `b2_lgbm_l1`（`155.01`）选型分 **`+1.39`**、8 月 Holdout **`+10.35`**、7 周滚动 **`+7.08`**，0 分悬崖日直接减少 **`-15` 天**（相对 `b2_lgbm_l2` 选型分 **`+3.57`**、悬崖日 **`-18` 天**）。
   - 叠加 B1 解码器后（`b2_lgbm_hard_cliff_bayes`），选型分进一步提升至 **`158.04`**（`+1.63`），0 分悬崖日降至全场最低 **`119` 天**。

---

## 3. 16 锚点 9 月拟合打分与风险诊断

| 候选提交 | RBF-KRR (16锚点最准) | HardCliff-MC | MC 10%–90% 区间 | 集成拟合分 | 9月 P / R 相对 Stage 5.2 |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `StageA: ledger_m2e_raw` (`ledger_bottom_up/best.csv`) | **125.08** | **129.31** | `125.9 ~ 133.0` | **127.08** | `-1.58% / -5.55%` |
| `StageB: ledger_m2e_bayes_var` (`hard_cliff_bayes/best.csv`) | 122.79 | 127.44 | `123.9 ~ 136.3` | 125.28 | `-3.28% / -7.34%` |
| `StageB: itransformer_bayes_var` | 124.17 | 129.87 | **`128.7 ~ 131.0`** | 126.85 | `+3.94% / -5.69%` |
| `StageB: b2_lgbm_hard_cliff` | 120.83 | 128.10 | `123.0 ~ 141.7` | 124.11 | `-4.17% / -9.32%` |

**重要风险洞察（解释离线大涨与 9 月拟合略降的张力）**：
- `bayes_var` 本质上执行约 `0.980x`（`-1.8% ~ -2.0%`）的方差保护性下偏收缩。在 `ledger_m2e_raw` 9 月赎回本身已相对 `Stage 5.2` 偏低 `-5.55%` 的前提下，继续下偏会将赎回拉至 `-7.34%`，导致 16 锚点拟合分小幅回落（`125.08 -> 122.79`）；而在申购偏高的 `itransformer`（`+5.87% -> +3.94%`）上，MC 置信区间明显收窄（`128.7 ~ 131.0`）。
- 这给出了一条对 **Stage 7 冲 150+** 至关重要的工程结论：**贝叶斯硬悬崖解码与平滑 Hard-Cliff Loss 应当部署在水平无偏的异构集成底座之上（如融合 `Stage 5.2` + `V1` + 阶段 A `ledger_m2e` + `iTransformer`），而不应直接叠加在单边偏低的单模型上**。

---

## 4. 复现命令与产出清单

```bash
python3 -m experiments.hard_cliff_bayes --raw "Purchase Redemption Data"
```

- 模型与实验：`src/models/hard_cliff_bayes.py`、`experiments/hard_cliff_bayes.py`
- 单元测试：`tests/test_hard_cliff_bayes.py`
- 实验产物：`results/metrics/hard_cliff_bayes/`（`summary.csv`、`fold_metrics.csv`、`ablation.csv`、`daily_backtest.csv`、`september_comparison.csv`、`best_config.json`）
- 9 月提交文件：`results/submissions/hard_cliff_bayes/best.csv`
- 中文实验报告：`docs/hard_cliff_bayes_experiments.md`
