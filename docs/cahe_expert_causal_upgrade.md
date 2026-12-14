# CAHE-CP-Huber 纯因果特征与模型升级（v1 → v2 → v3 → v4 → v5 → v6）实验报告

## 1. 背景与演进脉络

1. **v1 (`cahe_causal_upgrade_b.csv`)**：引入 `is_payday_spillover_next_mon`，在 9 月 22 日误触发。
2. **v2 (`cahe_causal_v2_huber_ridge_ipo.csv`)**：对全 25 维 CP-Huber 施加全局 L2 正则（`alpha = 1.5`），引起节假日/调休/月末最大 `8.81%` 非预期漂移。
3. **v3 (`no_ridge` / `selective_ridge α=0.5` + 因果 IPO)**：取消对 24 列基础特征的全局惩罚，将 9 月敏感日漂移压至 `0.84%`（`selective_ridge`）或保留完整发薪增益（`no_ridge`）。
4. **v4（正交法定日历 Redeem 校准）**：零改动 v3 Purchase 与 IPO 日，新增严格 `< cutoff_date` 的 `holiday_end_weekday`（`2014-09-08 +8.00%`）与 `makeup_sunday`（`2014-09-28 -8.94%`）无量纲位置校准。
5. **v5（前向峰值时点外推 + 去过度压扁幅度估计 + v4 日历赎回）**：彻底消除 9 月 IPO 公告前视争议，以 `< cutoff_date` 已完结月份周期外推（`history` / 100% 无标签 `detected`）与 `[1.0, 1.50]` 区间估计替代旧版 `0.40/1.30` 硬规则。
6. **v6（本轮纯因果收官精修）**：
   - **Purchase 端发薪去稀释**：将原合并特征 `is_payday_10_15_work` 拆分为 `payday_15_only`（仅 `is_payday_15_work`）与 `payday_10_15_split`（`is_payday_10_work + is_payday_15_work` 独立双列），避免 10 日稀释 15 日发薪主信号。
   - **Redeem 端双峰值估计器无参等权集成 (`peak_ensemble`)**：严格在 `< cutoff_date` 上分别运行 `peak_direct` 与 `peak_detected_balanced`，采用简单无参算术等权平均 `clip(0.5 * (m_direct + m_detected), 1.0, 1.50)`；仅当两者外推峰值日一致时施加集成倍率，早期折若不一致或无样本则安全回退 `1.0x`。

## 2. 4 个月严格按时间滚动回测对比（2014-05 至 2014-08，离线 300 分制硬悬崖代理）

| 变体（100% 纯因果） | 4个月均分 | 6–8月均分 | 8月留出分 | 4个月加权 WAPE | 8月加权 WAPE | 悬崖零分天数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cahe_cp_huber_base` | 149.81 | 149.69 | 166.98 | 19.37% | 15.27% | 49 |
| `causal_v4_no_ridge_ipo_calR` | 150.28 | 150.18 | 169.72 | 19.22% | 14.70% | 49 |
| `causal_v5_no_ridge_peak_direct_calR` | 149.37 | 148.97 | 165.28 | 19.74% | 15.87% | 50 |
| `causal_v5_no_ridge_peak_detected_calR` | **151.00** | **151.14** | **171.77** | 19.36% | **14.26%** | 49 |
| **`causal_v6_no_ridge_peak_ens_calR`** | **150.17** | **150.03** | **168.45** | 19.58% | 15.18% | **49** |
| **`causal_v6_payday15_no_ridge_peak_ens_calR`** | 147.06 | 149.99 | 166.89 | 20.75% | 15.26% | 54 |
| **`causal_v6_payday10_15_split_no_ridge_peak_ens_calR`** | 147.59 | 149.78 | 168.08 | 20.54% | 15.22% | 53 |

注：`peak_ensemble` 在 2014-05/06 冷启动安全回退 `1.0000x`；2014-07 双方一致外推 `2014-07-30`，学出等权倍率 `1.4741x`；2014-08 因 `history`（`08-28`）与 `detected`（`08-27`）外推日不一致，按保守交集规则安全回退 `1.0x`，避免了 `peak_direct` 在 `08-28` 的错位惩罚（8 月留出分较 `peak_direct` 回升 `+3.17`）。

## 3. 2014-09 精确审计与正交性核验

截至 `< 2014-09-01`，`history` 与 `detected` 一致外推出 **`2014-09-24`**，自动集成倍率 **`1.3854x`**（`0.5 * (1.320802 + 1.450000)`），对应 `2014-09-24` 赎回金额 **`398,380,006`** 分（原基座 `287,555,749` 分，`+38.54%`；相对 v5 `peak_direct` `+4.89%`）。

| v6 候选 CSV | `P 09-10` 相对 CAHE / v5 | `P 09-15` 相对 CAHE / v5 | 敏感保护日最大漂移 (日期) | `R 09-24` 倍率 / 金额（分） | 非事件 27日 R 变动 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`cahe_causal_v6_payday15_no_ridge_peak_ens_calR.csv`** | `-0.12%` / `-8.75%` | **`+10.73%`** / `-1.06%` | **`1.48%`** (`09-07`, ≤2% 达标) | `1.3854x` / `398,380,006` | **`0`** |
| **`cahe_causal_v6_payday10_15_split_no_ridge_peak_ens_calR.csv`** | `+9.15%` / `-0.28%` | **`+12.20%`** / `+0.25%` | `3.19%` (`09-07`) | `1.3854x` / `398,380,006` | **`0`** |
| **`cahe_causal_v6_no_ridge_peak_ens_calR.csv`** | `+9.46%` / **`0.00%`** | `+11.91%` / **`0.00%`** | `3.19%` (`09-07`) | `1.3854x` / `398,380,006` | **`0`** |

**正交性核验**：
- `v6_no_ridge_peak_ens_calR` 相对 `v5_no_ridge_peak_direct_calR`：Purchase 30 天最大绝对差异 **`0.000000%`**（0 天变动），非峰值 29 天 Redeem（含 `09-08 +8.00%`、`09-28 -8.94%`）最大绝对差异 **`0.000000%`**（0 天变动），严格仅改动 `2014-09-24 R` 1 格。
- `payday_15_only` 与 `payday_10_15_split` 的 Redeem 30 天与 `v6_no_ridge_peak_ens_calR` 逐字节完全一致。
- 全部既有 `v3` / `v4` / `v5` / `cahe_causal_ipo_only.csv` 逐字节不变。

## 4. 交付 CSV 清单与复现命令

- `results/submissions/cahe_expert_causal/cahe_causal_v6_payday15_no_ridge_peak_ens_calR.csv`（主候选 A：`payday_15_only` + `peak_ensemble` + `v4` 日历 Redeem，敏感日漂移 `1.48%`）
- `results/submissions/cahe_expert_causal/cahe_causal_v6_payday10_15_split_no_ridge_peak_ens_calR.csv`（主候选 B：`payday_10_15_split` + `peak_ensemble` + `v4` 日历 Redeem）
- `results/submissions/cahe_expert_causal/cahe_causal_v6_no_ridge_peak_ens_calR.csv`（纯峰值集成单变量对照）

```bash
python3 -m experiments.cahe_expert_causal
python3 -m pytest -q tests/test_cahe_expert_causal.py
```
