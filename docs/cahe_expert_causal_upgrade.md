# CAHE-CP-Huber 纯因果特征与模型升级（v1 → v2 → v3 → v4）实验报告

## 1. 背景与演进脉络

1. **v1 (`cahe_causal_upgrade_b.csv`, 线上实测 `157.1092`)**：引入 `is_payday_spillover_next_mon` 在 9 月 22 日误触发，拖累申购预测。
2. **v2 (`cahe_causal_v2_huber_ridge_ipo.csv`)**：对整个 25 维 CP-Huber 设计矩阵施加全局 L2 正则（`alpha = 1.5`），导致 9 月节假日/调休/月末申购系数被过度压缩（最大非预期漂移 `8.81%`）。
3. **v3 (`cahe_causal_v3_payday1015_selective_ridge_ipo.csv`, 线上实测 `161.0844`，较原纯因果冠军 `158.6410` 净涨 `+2.4434`)**：取消对原版 24 维基础列的 Ridge 惩罚，仅对新增 `is_payday_10_15_work` 单列施加历史折选优的轻量 L2 收缩（`alpha_sel = 0.5`），叠加因果 CSRC 2014 IPO 单峰赎回校准（`shrink=0.40, cap=1.30`），将 9 月敏感日漂移收口至 **`0.84%`**。
4. **v4（本轮纯因果升级，正交法定日历 Redeem 校准）**：在**零改动 v3 Purchase 端**、**零覆盖因果 IPO 赎回日**的前提下，为 Redeem 端补齐一个严格 `< cutoff_date` 的纯历史法定日历事件校准模块，覆盖 `holiday_end_weekday`（非周末假期末日）与 `makeup_sunday`（周日调休工作日）。

## 2. v4 纯因果日历 Redeem 校准机制（100% 零泄露、严格正交）

核心函数位于 `src/models/cahe_expert_causal.py`：
- `estimate_causal_calendar_redeem_params(history_df, calendar_df, cutoff_date, ...)`
- `apply_causal_calendar_redeem_calibration(redeem_pred, target_dates, calendar_df, params, exclude_dates=...)`

机制要点：
1. **严格时间边界**：在任意预测起点 `cutoff_date`（各折为目标月 1 日），仅使用 `date < cutoff_date` 的历史数据；每个历史事件日 `d` 的基准水平 `W_d`（最近 20 个普通工作日赎回中位数）与 `R_d`（最近 8 个普通周末赎回中位数）均严格在 `date < d.replace(day=1)` 上计算。
2. **无量纲位置估计与小样本收缩**：
   - 计算历史位置 `pos_d = clip((actual_d - R_d) / (W_d - R_d), 0.0, 1.5)`，取历史同类样本中位数 `pos_hat`；
   - 基于目标月前最近 20 个普通工作日中位数 `W_t` 与 8 个普通周末中位数 `R_t` 构造目标参考水平 `target_ref = R_t + pos_hat * (W_t - R_t)`；
   - 按小样本贝叶斯收缩权重 `shrink = n / (n + 3.0)` 与原基线预测融合，并施加单日硬上限（`holiday_end_weekday` 上限 `±8%`，`makeup_sunday` 上限 `±10%`）；无前置样本时自动安全回退为 `0%`。
3. **严格正交优先级**：对普通工作日、普通周末及 `exclude_dates`（如 `2014-09-24` IPO 日）保持 **`0.00%`** 变动。

## 3. 4 个月严格按时间滚动回测消融（2014-05 至 2014-08，离线 300 分制硬悬崖代理指标）

### 3.1 全变体汇总（`results/metrics/cahe_expert_causal/feature_ablation.csv`）

| 变体（均为 100% 纯因果） | 4个月均分 | 6–8月均分 | 8月留出代理分 | 4个月加权 WAPE | 8月加权 WAPE | 悬崖零分天数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cahe_cp_huber_base`（原纯因果冠军） | 149.81 | 149.69 | 166.98 | 19.37% | 15.27% | 49 |
| `causal_ipo_only`（最简纯因果对照，逐字节冻结） | 149.93 | 149.85 | 168.25 | 19.28% | 14.79% | 49 |
| `causal_v3_payday1015_no_ridge_ipo`（v3-A） | 150.28 | 150.18 | 169.72 | 19.25% | 14.70% | 49 |
| `causal_v3_payday1015_selective_ridge_ipo`（v3-B, α=0.5） | 150.52 | 150.09 | 168.79 | 19.12% | 14.71% | 49 |
| **`causal_v4_calR_only`**（仅加纯因果日历 Redeem） | **149.82** | **149.70** | 166.98 | **19.33%** | 15.27% | 49 |
| **`causal_v4_selective_ridge_ipo_calR`**（v4-B 主候选） | **150.52** | **150.09** | 168.79 | **19.09%** | 14.71% | 49 |
| **`causal_v4_no_ridge_ipo_calR`**（v4-A） | **150.28** | **150.18** | **169.72** | **19.22%** | **14.70%** | 49 |

### 3.2 v4 逐折前置样本与自动修正审计（`results/metrics/cahe_expert_causal/backtest_folds.csv`）

| 回测折 (`cutoff_date`) | `holiday_end` 前置样本数 | `makeup_sunday` 前置样本数 | 折内触发事件与自动修正 | 相对对应 v3 / base 离线变化 |
| :--- | :---: | :---: | :--- | :--- |
| `month_2014-05` (`< 2014-05-01`) | 4 | 3 | `2014-05-04 (makeup_sunday): +10.00%` | 预测 `1.914e8 → 2.105e8`（实值 `4.132e8`），4月 WAPE `-0.034pp` |
| `month_2014-06` (`< 2014-06-01`) | 4 | 4 | `2014-06-02 (holiday_end_weekday): +0.05%` | 赎回代理 `107.2865 → 107.3039`（综合 `+0.0095`） |
| `month_2014-07` (`< 2014-07-01`) | 5 | 4 | 无目标月事件（0% 变动） | `0.0000` |
| `month_2014-08` (`< 2014-08-01`) | 5 | 4 | 无目标月事件（0% 变动） | `0.0000` |

## 4. 2014-09 自动校准与严格正交性审计

截至 `< 2014-09-01`，目标月前置基准为 `W_t = 278,079,012.5`（最近 20 普通工作日中位数）、`R_t = 193,667,876.5`（最近 8 普通周末中位数）：

- **`2014-09-08` (`holiday_end_weekday`，中秋假期末日周一)**：
  - 前置历史样本（5 个）：`2013-10-07`、`2014-01-01`、`2014-02-06`、`2014-04-07`、`2014-06-02`
  - 估计位置 `pos_hat = 0.1320` → `target_ref = 204,894,328`，原基线 `166,407,385`（`raw_ratio = 1.2313`），收缩权重 `5 / 8 = 0.625` → 收缩后 `+14.46%`，触发 `±8%` 硬上限，最终调整 **`+8.00%`**（`166,407,385 → 179,719,976`）。
- **`2014-09-28` (`makeup_sunday`，国庆调休周日)**：
  - 前置历史样本（4 个）：`2013-09-22`、`2013-09-29`、`2014-01-26`、`2014-05-04`
  - 估计位置 `pos_hat = 1.5000` → `target_ref = 320,213,659`，原基线 `379,601,264`（`raw_ratio = 0.8436`），收缩权重 `4 / 7 = 0.5714` → 收缩后 **`-8.94%`**（位于 `±10%` 上限内），最终调整 **`-8.94%`**（`379,601,264 → 345,665,490`）。

**正交性核验（对比 `v3`）**：
- `v4_selective_ridge_ipo_calR` vs `v3_selective_ridge_ipo`：Purchase 30 天最大绝对差异 **`0.00%`**（0 天变动）；Redeem 除 `09-08`、`09-28` 外的其余 28 天（含 `09-24` IPO 日）最大绝对差异 **`0.00%`**（0 天变动）。
- `v4_no_ridge_ipo_calR` vs `v3_no_ridge_ipo`：Purchase 30 天最大绝对差异 **`0.00%`**（0 天变动）；Redeem 其余 28 天最大绝对差异 **`0.00%`**（0 天变动）。
- `cahe_causal_ipo_only.csv` 保持逐字节冻结（SHA-256 `664aebd79549531e...`）。

## 5. 交付 CSV 清单与复现命令

- `results/submissions/cahe_expert_causal/cahe_causal_v4_selective_ridge_ipo_calR.csv`（**v4 纯因果主候选**）
- `results/submissions/cahe_expert_causal/cahe_causal_v4_no_ridge_ipo_calR.csv`（**v4 无正则申购 + IPO + 日历赎回**）
- `results/submissions/cahe_expert_causal/cahe_causal_v4_calR_only.csv`（**v4 单模块日历赎回对照**）
- `results/submissions/cahe_expert_causal/cahe_causal_v3_payday1015_selective_ridge_ipo.csv`（**v3 已验证线上 161.0844**）
- `results/submissions/cahe_expert_causal/cahe_causal_v3_payday1015_no_ridge_ipo.csv`
- `results/submissions/cahe_expert_causal/cahe_causal_ipo_only.csv`（**逐字节冻结**）

```bash
python3 -m experiments.cahe_expert_causal
python3 -m pytest -q tests/test_cahe_expert_causal.py
```
