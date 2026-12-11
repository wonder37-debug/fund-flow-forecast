# 第二轮外部算法复现与协议对齐验证报告

## 1. 评估协议升级：修正第一轮线性主干偏差，完全对齐 Codex PR #33

第一轮研究在离线回测中使用了 `CAHE-CP-Huber` 的线性主干（未含普通日冻结神经融合 `CP-iTransformer + CP-MLP`），而最终候选却叠加在完整 `CAHE-CP-Huber` 之上。本轮在 `src/models/highscore_gemini_round2/protocol.py` 中彻底消除了这一口径偏差：

1. **主协议（完整 `CAHE-CP-Huber` 四折固定 30 天）**：
   - 四个固定 30 天窗口：`2014-05-01..05-30`、`2014-06-01..06-30`、`2014-07-01..07-30`、`2014-08-01..08-30`（`cutoff` 分别为上月最后一日）。
   - 直接加载仓内冻结的 5 种子 `CP-iTransformer` 与 `CP-MLP` 普通日预测、保护日规则与冻结 `TNE+WHC` 赎回预测，按官方指数悬崖公式 `10 * exp(-e / 0.25)`（$e \le 0.3$，否则 0；申购 45%、赎回 55%）打分。
   - **逐小数位对齐核验**：本轮复算得到的完整 `CAHE` 四折均分为 **149.748**（8 月 **171.019**），完整 `CAHE-CP-Huber` 四折均分为 **152.598**（8 月 **170.616**），与 Codex PR #33 报告数字完全一致（单元测试 `test_full_cahe_protocol_matches_codex_anchor` 锁定校验）。
   - 同步输出逐日表 `results/metrics/highscore_gemini_round2/fixed30_daily.csv`（含 `fold, cutoff, date, model, scope, actual_p, pred_p, actual_r, pred_r, p_err, r_err, comp_exp_day`），可直接与 Codex 逐日盲签结果对齐。
2. **补充协议（11 折组件主干）**：
   - 保留 4 自然月 + 7 滚动 30 天周窗的 11 折回测，并在 `supplement_11f_folds.csv` 中显式标记 `scope="component_backbone_11f"`，严禁将 11 折组件分直接等同于完整 `CAHE-CP-Huber` 增益。

---

## 2. 本轮新增复现与自主机制代码清单

| 方向 | 模型代号 | 外部来源 / 复现类型 | 代码文件与函数 | 核心算法实现 |
|---|---|---|---|---|
| **D2** | `d2_hetero_6ch` | 本轮 D1 实证驱动（自主异构） | `channel_models.py::predict_d2_heterogeneous_6ch` | `share_amt` 余额×衰减收益率递推；`p_bank` CP-Huber；`p_bal`/`tftobal` 近端衰减对数 Huber；`consume` 35日衰减+阻尼趋势对数 Huber；`tftocard` 50% CP-Huber + 50% 对数 Huber |
| **D2** | `d2_tree_hybrid_6ch` | 树模型对照 | `channel_models.py::predict_d2_tree_hybrid_6ch` | 非线性通道采用浅层正则化 `ExtraTreesRegressor(max_depth=4, min_samples_leaf=5)` 与对数 Huber 50/50 混合 |
| **F** | `d2_hetero_6ch_f_event` | 分渠道事件响应（替代第一轮总额 EB） | `channel_models.py::apply_f_channel_hierarchical_holiday_calibration` | 按渠道分别计算 `<= cutoff` 历史残差事件倍率（假日/调休/节前/节后），按样本量向 1.0 收缩，同时强制 `share_amt = 1.0` |
| **D3** | `d3_mint_shrink_*` | Wickramasuriya et al. (2019)（理论实现） | `channel_models.py::mint_shrink_reconcile` | 构建 2 层求和矩阵 $S$，基于 `<= cutoff` 稳健截尾样本内残差协方差与对角收缩（$\lambda=0.6$）求解最优一致性协调 $\tilde{y} = S(S^\top W^{-1} S)^{-1} S^\top W^{-1}\hat{y}$ |
| **E1** | `e1_dynamic_cohorts` | 行为分群（严格 `<= cutoff` 动态重算） | `user_behavior_models.py::predict_e1_dynamic_cohorts` | 在每个 `cutoff` 内按 60 天交易频次、历史最大赎回/余额（5万元）与首交易时间动态划分 4 群（大户/高频核心/近期新增/低频），分群对数 Huber 加总 |
| **E2** | `e2_channel_hurdle` | Two-Part / Hurdle 生成模型 | `user_behavior_models.py::predict_e2_channel_hurdle` | 剥离 `share_amt` 后，对 5 条活跃渠道分别用对数 Huber 预测活跃人数 $N_{c,t}$ 与条件单笔额 $A_{c,t}$ 并相乘，解决第一轮人数线性外推过冲 |
| **E3** | `e3_catfood_10k_split` / `e3_whale_split_50k` | **`CatFoodDM` (`R2-S03`) 受启发独立重构** + 5万对照 | `user_behavior_models.py::predict_e3_whale_separation` | 按单笔交易额阈值（1 万元 / 5 万元）切分普通层（CP-Huber）与大额层（预测笔数 × 5%–90% Winsorized 截尾条件客单价 + 对数 Huber 混合） |
| **G1** | `g1_stock_flow_turnover` | 金融现金流存量-流量新机制 | `stock_flow_models.py::predict_g1_stock_flow_turnover` | 预测 5 条活跃渠道余额周转率 $r_{c,t}=Y_{c,t}/B_{t-1}$ 与日收益率，按 $B_t = B_{t-1} + P_t - R_t$ 闭环递推 30 天 |
| **G2** | `g2_state_space_ucm` | 状态空间卡尔曼滤波新机制 | `stock_flow_models.py::predict_g2_state_space_ucm` | `statsmodels` `UnobservedComponents`（`local level` + 确定性 7 日季节项 + 假日/月初月末外生变量）在 $\log(Y)$ 空间滤波外推并做截尾 Duan 涂抹还原 |

---

## 3. 零泄漏验证、运行环境与一键复现命令

- **运行环境**：Python 3.11 / NumPy / pandas / scikit-learn / statsmodels（纯 CPU，端到端全量运行耗时 **100.15 秒**）。
- **零泄漏与回归验证**：`tests/test_highscore_gemini_round2.py` 对上述全部 D2/D3/E1/E2/E3/F/G1/G2 模型实施了严格的未来标签扰动测试（`report_date > cutoff` 乘以 `17.3` 加 `9.9e7` 后断言预测在 `atol=1e-7` 内完全一致），同时校验了 MinT-Shrink 加总一致性、完整 `CAHE-CP-Huber` 四折对齐精度，以及 5 份 9 月候选 CSV 非目标列的逐字节一致性。

```bash
# 1. 运行第二轮全量真实数据实验（需指定官方原始数据目录）
MPLBACKEND=Agg python3 -m experiments.highscore_gemini_round2 --raw-dir /tmp/raw_tianchi

# 2. 运行第二轮 + 第一轮 + 既有用例全量回归测试
MPLBACKEND=Agg python3 -m pytest -q tests/test_highscore_gemini_round2.py tests/test_highscore_gemini.py tests/test_cahe_purchase_huber.py tests/test_cahe.py
```
