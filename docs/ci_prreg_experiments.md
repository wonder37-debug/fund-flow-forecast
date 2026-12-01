# Stage 6.3：CI / PRReg 独立模型研究实验报告

## 1. 研究目标与理论依据

本实验基于合并 PR #9（Chronos-2）和 PR #10（TabPFN-TS）后的最新 `main`（`a3b9c9d`）创建 `feature/ci-prreg` 分支，系统研究线性时序预测中的 **通道独立（Channel-Independent, CI）**、**通道依赖（Channel-Dependent, CD）** 以及 **带正则化的残差预测（PRReg: Predict Residuals with Regularization）** 策略，并在真实余额宝资金流数据上开展配对消融与有限调参。

**核心参考文献与实现对齐**：
- **CI-NLinear / CI-DLinear**：Zeng et al., *Are Transformers Effective for Time Series Forecasting?* (AAAI 2023)。NLinear 减去回看窗口末值 $x_{L-1}$ 缓解分布偏移；DLinear 采用 7 日移动平均核分离趋势项与季节项。
- **CI-RLinear**：Li et al., *Revisiting Long-term Time Series Forecasting: An Investigation on Linear Mapping* (2023)。结合可逆实例标准化（RevIN）与单层线性映射。
- **PRReg**：Han, Ye & Zhan, *The Capacity and Robustness Trade-off: Revisiting the Channel Independent Strategy for Multivariate Time Series Forecasting* (IEEE TKDE 2024; [arXiv:2304.05206](https://arxiv.org/abs/2304.05206); [hanlu-nju/channel_independent_MTSF](https://github.com/hanlu-nju/channel_independent_MTSF))。在高容量展平 CD 线性骨干上结合 `pred_residual`（减末值预测残差）与显式 L2 正则化，在保留跨通道建模能力的同时抑制分布漂移下的过拟合。

**可复现性与工程设计**：
- 纯 NumPy / SciPy / scikit-learn 确定性闭式实现（`src/models/ci_prreg.py`），**零 `torch` 依赖**，完全兼容仓库默认 CI 环境（`requirements-stage3.txt`）；
- 复用 `src/data/champion.py` 点时面板、`src/models/chronos2.py` 严格因果 `align_macro_strictly_past`（无 `bfill` 泄漏）、`periodic_median_base` 及一致的 `champion_consistent_base`；
- 全套 27 个独立配置 + 1 个分目标最优组合 × 11 折滚动回测总耗时 **28.9 秒**，完整版本与数据 SHA256 指纹见 `results/metrics/ci_prreg/reproducibility.json`。

## 2. 第一阶段：原版基线对照（CI vs CD vs PRReg）

在完全相同的纯时序滑窗条件（2014-03 起平稳期、回看 `L=28`、直接金额、无外部特征）下，7 个原版基线的 11 折回测结果直接印证了 Han et al. (TKDE 2024) 的核心理论：

| 原版基线 | 策略 | 开发选型分 `selection_cliff` | 相对同骨干 CI 的 Δ | 8 月留出（自然月 / 30天） | 全 4 月 / 7 周窗均分 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`b3_prreg_base`（原论文 PRReg）** | PRReg (`alpha=20`) | **126.85** | **`+55.74`** (vs CD-NLinear) | 138.11 / 131.98 | **127.93 / 130.57** |
| `b1_ci_nlinear` | CI | 123.81 | — | 131.87 / 141.26 | 124.21 / 130.69 |
| `b1_ci_rlinear` | CI (RevIN) | 117.16 | — | 129.79 / 139.69 | 118.96 / 125.54 |
| `b1_ci_dlinear` | CI (MA-7) | 117.10 | — | 138.61 / 142.09 | 123.27 / 125.06 |
| `b2_cd_nlinear` | CD (`alpha=0.1`) | 71.11 | `-52.69` | 104.63 / 106.09 | 91.69 / 82.77 |
| `b2_cd_rlinear` | CD (`alpha=0.1`) | 67.63 | `-49.53` | 96.79 / 97.29 | 92.26 / 75.54 |
| `b2_cd_dlinear` | CD (`alpha=0.1`) | 50.23 | `-66.87` | 102.18 / 97.98 | 77.95 / 58.49 |

- **CD 在小样本非平稳资金流上严重过拟合**：三种线性骨干切换为弱正则 CD 后，开发选型分均暴跌 **`-49.5 ~ -66.9` 分**。
- **PRReg 逆转 CD 并超越全部 CI 基线**：通过残差预测 + 强 L2 正则化，`b3_prreg_base` 比 `b2_cd_nlinear` 反弹 **`+55.74` 分**，且超过 `CI-NLinear`（`+3.04`）、`CI-RLinear`（`+9.69`）和 `CI-DLinear`（`+9.75`）。

## 3. 第二、三阶段：配对消融、有限调参与 6 个固定对照汇总

完整逐折指标见 `results/metrics/ci_prreg/fold_metrics.csv`，配对消融见 `results/metrics/ci_prreg/ablation.csv`，汇总见 `results/metrics/ci_prreg/summary.csv`（严格按 7 月 31 日前 5 个成熟窗口的 `selection_cliff` 选型，8 月留出评估）：

| 模型 / 固定对照 | 开发选型分 `selection_cliff` | 开发申购 / 赎回 | 8 月留出（自然月 / 30天） | 全 4 月均分 | 全 7 周窗均分 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 固定对照：`ref_chronos2` (PR #9) | 170.42 | 172.16 / 168.99 | 163.07 / 166.08 | 162.01 | 170.70 |
| **固定对照：`ref_stage52_hybrid` (线上 141.02)** | **152.56** | **173.78** / 135.21 | **169.36 / 168.28** | **152.57** | **157.61** |
| 固定对照：`ref_tabpfn_ts` (PR #10) | 152.29 | 168.75 / 138.82 | 148.24 / 164.08 | 147.50 | 151.96 |
| **★ `a6_target_specific_best`（入选）** | **147.45** | **159.20 / 137.84** | 140.18 / 145.16 | 133.28 | 140.30 |
| 固定对照：`ref_gemini_v1` (线上 140.68) | 140.71 | 147.44 / 135.21 | 167.74 / 163.76 | 145.12 | 150.75 |
| 固定对照：`ref_champion_repair` | 140.43 | 158.24 / 125.86 | 161.39 / 160.12 | 145.60 | 145.66 |
| **`a4_ci_rlinear_resid`（单模型第一）** | **137.50** | 137.08 / **137.84** | 144.08 / 148.84 | 128.96 | 136.88 |
| **`a5_prreg_resid_L14_alpha100_fin`（单模型第二）** | **137.47** | 142.76 / 133.14 | 149.34 / 153.50 | **135.24** | 136.94 |
| 固定对照：`ref_champion_orig` (线上 110.03) | 134.04 | 145.08 / 125.01 | 152.28 / 147.15 | 135.52 | 139.07 |
| `a5_prreg_resid_L14`（缩短回看窗 `L=14`） | 131.12 | 126.99 / 134.49 | 148.91 / 149.45 | 131.06 | 130.89 |
| `a4_prreg_resid_grouped_split`（残差+分群+拆分） | 130.83 | 136.66 / 126.07 | **156.69 / 156.48** | 126.93 | 134.60 |
| `a5_prreg_resid_alpha_high`（强正则 `alpha=100`） | 128.36 | 119.22 / 135.84 | 147.02 / 153.00 | 122.79 | 127.86 |
| `b3_prreg_base`（原版 PRReg） | 126.85 | 156.77 / 102.37 | 138.11 / 131.98 | 127.93 | 130.57 |
| `a1_win_120_prreg`（近 120 天 PRReg） | 125.74 | **159.20** / 98.37 | 122.66 / 118.57 | 119.00 | 122.65 |
| `a4_prreg_resid_periodic`（周期底座残差） | 122.41 | 106.27 / 135.62 | 148.01 / 153.71 | 116.88 | 129.63 |
| `a5_prreg_resid_L42`（加长回看窗 `L=42`） | 119.31 | 107.12 / 129.28 | 101.00 / 92.01 | 98.42 | 114.34 |
| `a4_prreg_resid_champion`（一致 Champion 底座） | 116.75 | 128.66 / 107.01 | 153.36 / 148.66 | 127.80 | 115.14 |

### 五项重点检验结论

1. **历史窗口与 2014-03 平稳期**：PRReg 与 CI-RLinear 使用全量历史（含 2013 爆发期）分别退步 `-6.21` 与 `-21.71`；截断至 `2014-03-01` 平稳期仍是线性模型避免分布偏移的首要前提。
2. **未来日历、滞后趋势与金融特征**：在直接金额空间叠加日历会与 `x_last` 锚点冲突，但在统计残差空间（`a5_prreg_resid_L14_alpha100_fin`）叠加未来日历与严格因果金融特征（7 日年化与 Shibor）带来显著净收益（相对 `L=14` 提升 `+6.35` 至 `137.47`，全 4 月均分升至 `135.24`）。
3. **直接金额预测 vs 统计底座残差预测**：直接金额预测在赎回端受 6 月末季末脉冲干扰（开发赎回仅 `100~102`）；改为预测**中位数周期底座对数残差**（且不重复减去单日噪声 `x_last`）后，开发赎回暴涨 **`+33 ~ +45` 分**（`a4_ci_rlinear_resid = 137.84`，`a4_prreg_resid_periodic = 135.62`）。
4. **大小额分群与消费/转出拆分**：直接金额空间分群会进一步切碎本就紧张的小样本；但在统计残差空间叠加分群与消费/转出拆分（`a4_prreg_resid_grouped_split`）将开发分推高 `+8.42` 至 `130.83`，并取得全部线性模型最高的 8 月留出表现（**`156.69 / 156.48`**）。
5. **小样本正则化与模型容量**：在 60–150 天的小样本场景下，**控容量 + 强正则**收益明确——缩短回看窗口 `L=14` 提升 `+8.71`，提高正则 `alpha=100` 提升 `+5.95`，而拉长到 `L=42` 因过拟合导致 8 月留出暴跌至 `101.00`。

## 4. 9 月预测审计与结论

入选方案 `a6_target_specific_best`（`a1_win_120_prreg` 申购 + `a4_ci_rlinear_resid` 赎回）生成的 9 月提交文件 `results/submissions/ci_prreg/best.csv`（SHA256: `406ffd4fd28afa8ac8c001cf88be9482df2cfa777888c50871474793cccc714d`）：
- **均值结构稳健**：申购均值 `2.449` 亿分、赎回均值 `2.516` 亿分、30 天净流出 `-2.02` 亿分，与 Stage 5.2（`2.523 / 2.624 / -3.04`）高度同向，未出现 Chronos-2 的 8 月末脉冲外推漂移。
- **10 锚点代理验证**：ML 集成预估 **`133.61`**、GPR `140.70 ± 26.23`、硬悬崖 MC **`133.70 ± 11.50`**（悬崖触发率 `16.31%`）。主要扣分点为申购端未引入中秋日历（`09-06~08` 偏高至 `2.18` 亿分）以及 `09-28` 调休赎回偏高（`4.60` 亿分）。
- **结论**：**保留 Stage 5.2（`masked_p_v1_r_hybrid.csv`, 线上 141.0157）作为当前线上主提交**。线性 CI/PRReg 模型在纯小样本条件下验证了通道独立性与 PRReg 强正则理论的有效性，其中 `a4_ci_rlinear_resid`（开发赎回 `137.84`）与 `a5_prreg_resid_L14_alpha100_fin`（全 4 月 `135.24`）可作为低方差线性基学习器参与后续多范式集成。

## 5. 复现命令与测试

```bash
python3 -m experiments.ci_prreg --raw "Purchase Redemption Data"
python3 -m pytest -q
```
