# CAHE-CP-Huber 纯因果特征与模型升级（v1 → v2 → v3 → v4 → v5）实验报告

## 1. 背景与演进脉络

1. **v1 (`cahe_causal_upgrade_b.csv`)**：引入 `is_payday_spillover_next_mon`，在 9 月 22 日误触发。
2. **v2 (`cahe_causal_v2_huber_ridge_ipo.csv`)**：对全 25 维 CP-Huber 施加全局 L2 正则（`alpha = 1.5`），引起节假日/调休/月末最大 `8.81%` 非预期漂移。
3. **v3 (`no_ridge` / `selective_ridge α=0.5` + 因果 IPO)**：取消对 24 列基础特征的全局惩罚，将 9 月敏感日漂移压至 `0.84%`（`selective_ridge`）或保留完整发薪增益（`no_ridge`）。
4. **v4（正交法定日历 Redeem 校准）**：零改动 v3 Purchase 与 IPO 日，新增严格 `< cutoff_date` 的 `holiday_end_weekday`（`2014-09-08 +8.00%`）与 `makeup_sunday`（`2014-09-28 -8.94%`）无量纲位置校准。
5. **v5（本轮纯因果升级，前向峰值时点外推 + 去过度压扁幅度估计 + v4 日历赎回）**：
   - 彻底消除 9 月 IPO 公告（发布于 `2014-09-16`）前视争议：目标月峰值日期完全由 `< cutoff_date` 已完结月份周期外推（`history` 历史标签周期外推，或 `detected` **100% 无标签纯流水检测外推**），代码中严禁硬编码 `2014-09-24`。
   - 替代旧版过度压扁的 `0.40` 收缩 / `1.30` 封顶（`1.2283x`），采用放宽至合理区间 `[1.0, 1.50]` 的纯历史 `peak_direct`（滚动残差对数中位 + 温和收缩 `n/(n+1)`）与 `peak_detected_balanced`（PR #40 纯流水 27 族中位投票）估计器。
   - 与 v4 的 Purchase（30 天 `0.000000%` 变动）和日历 Redeem（`09-08`、`09-28` 及全部 29 个非峰值日 `0.000000%` 变动）保持严格正交。

## 2. v5 核心模块设计（`src/models/cahe_expert_causal.py`）

- `extrapolate_causal_peak_date(target_dates, cutoff_date, mode="history"|"detected", ...)`：仅使用 `< min(cutoff_date, target_month_start)` 已完结月份峰值，按星期众数（并列取近期）+ 月内倒数周序中位数外推目标月峰值日。
- `estimate_causal_peak_multiplier(history_df, monthly_panels, cutoff_date, method="peak_direct"|"peak_detected_balanced", cap_bounds=(1.0, 1.50), ...)`：
  - `peak_direct`：基于前置已完结月折的 `log(actual / base_pred)` 月均值中位数，经 `n / (n + 1)` 温和收缩并截断到 `[1.0, 1.50]`。
  - `peak_detected_balanced`：100% 无标签，从前置已完结月折普通工作日最大低估日自动检测峰值，跨 27 组 `(window, stat)` 参照族做并列中位投票并截断到 `[1.0, 1.50]`。
- `apply_causal_peak_redeem_calibration(...)`：仅作用于外推峰值日，并将已校准峰值日传入日历模块 `exclude_dates`，确保冲突时显式优先级（不双重叠加）。

## 3. 4 个月严格按时间滚动回测对比（2014-05 至 2014-08，离线 300 分制硬悬崖代理）

### 3.1 v4 vs v5 汇总（`results/metrics/cahe_expert_causal/feature_ablation.csv`）

| 变体（100% 纯因果） | 4个月均分 | 6–8月均分 | 8月留出分 | 4个月加权 WAPE | 8月加权 WAPE | 悬崖零分天数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cahe_cp_huber_base` | 149.81 | 149.69 | 166.98 | 19.37% | 15.27% | 49 |
| `causal_v4_no_ridge_ipo_calR` | 150.28 | 150.18 | 169.72 | 19.22% | 14.70% | 49 |
| `causal_v4_selective_ridge_ipo_calR` | 150.52 | 150.09 | 168.79 | 19.09% | 14.71% | 49 |
| **`causal_v5_no_ridge_peak_detected_calR`** | **151.00** | **151.14** | **171.77** | 19.36% | **14.26%** | **49** |
| `causal_v5_no_ridge_peak_direct_calR` | 149.37 | 148.97 | 165.28 | 19.74% | 15.87% | 50 |
| `causal_v5_selective_ridge_peak_direct_calR` | 149.62 | 148.88 | 164.35 | 19.60% | 15.88% | 50 |

### 3.2 v5 逐折外推日期与倍率审计（`results/metrics/cahe_expert_causal/backtest_folds.csv`）

| 回测折（`cutoff_date`） | `peak_direct` (`history`) 外推日 / 倍率 | `peak_detected_balanced` (`detected`) 外推日 / 倍率 | 说明 |
| :--- | :---: | :---: | :--- |
| `month_2014-05` (`< 2014-05-01`) | 无前置样本 / `1.0000x` | 无前置样本 / `1.0000x` | 冷启动安全回退 `1.0x` |
| `month_2014-06` (`< 2014-06-01`) | 无前置样本 / `1.0000x` | `2014-06-25` / `1.0000x` | 仅 1 个前置检测折（无信息折），安全回退 `1.0x` |
| `month_2014-07` (`< 2014-07-01`) | `2014-07-30` / `1.4482x` | `2014-07-30` / `1.5000x` | 均外推月末周三，7月代理分较 v4 `+0.82` |
| `month_2014-08` (`< 2014-08-01`) | `2014-08-28` / `1.2885x` | **`2014-08-27` / `1.4000x`** | `detected` 精准命中 08-27（8月代理 `+2.05`）；`history` 推得周四 08-28 错位 |

## 4. 2014-09 自动外推与严格正交性审计

截至 `< 2014-09-01`，`history`（前置 `06-17, 06-25, 07-24, 08-27`）与 `detected`（纯流水自动检出 `05-28, 06-25, 07-21, 08-27`）均严格外推出 **`2014-09-24`**（9 月最后一个周三），原基座赎回 `287,555,749` 分（v4 为 `353,192,906` 分）：

| v5 候选 CSV | 对照 v4 基线 | 外推峰值日 | 自动倍率 | `09-24` R 金额（分） | 相对 v4 变动 | Purchase 30日最大差 | 非峰值 29日 R 最大差 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cahe_causal_v5_no_ridge_peak_direct_calR.csv` | `v4_no_ridge_ipo_calR` | `2014-09-24` | **`1.3208x`** | `379,804,176` | `+7.53%` | **`0.000000%`** | **`0.000000%`** |
| `cahe_causal_v5_no_ridge_peak_detected_calR.csv` | `v4_no_ridge_ipo_calR` | `2014-09-24` | **`1.4500x`** | `416,955,836` | `+18.05%` | **`0.000000%`** | **`0.000000%`** |
| `cahe_causal_v5_selective_ridge_peak_direct_calR.csv` | `v4_selective_ridge_ipo_calR` | `2014-09-24` | **`1.3208x`** | `379,804,176` | `+7.53%` | **`0.000000%`** | **`0.000000%`** |

## 5. 交付 CSV 清单与复现命令

- `results/submissions/cahe_expert_causal/cahe_causal_v5_no_ridge_peak_direct_calR.csv`（主候选 A：`v4_no_ridge` Purchase + `peak_direct` + `v4` 日历 Redeem）
- `results/submissions/cahe_expert_causal/cahe_causal_v5_no_ridge_peak_detected_calR.csv`（主候选 B：`v4_no_ridge` Purchase + 纯流水 `peak_detected_balanced` + `v4` 日历 Redeem）
- `results/submissions/cahe_expert_causal/cahe_causal_v5_selective_ridge_peak_direct_calR.csv`（稳健对照：`v4_selective_ridge` Purchase + `peak_direct` + `v4` 日历 Redeem）
- 历史 `v4` / `v3` / `cahe_causal_ipo_only.csv`（SHA-256 `664aebd79549531e...`）全部保持完整不变。

```bash
python3 -m experiments.cahe_expert_causal
python3 -m pytest -q tests/test_cahe_expert_causal.py
```
