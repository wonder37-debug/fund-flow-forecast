# Stage 4 总结

Stage 4 候选 `mixed_base_lgbm_leaf12.csv` 实际线上得分 **136.9298**，比 Gemini V1 的 **140.6838** 低 **3.7540 分**。Gemini V1 仍是已核验的最高分模型。Stage 4 已评测文件的 SHA256 为 `0895fe587d7316a07662f83b281b3fbdd69c3b024f3d0a1cd72251d2bd1aeb38`。 [已评测 CSV](../results/submissions/stage4/mixed_base_lgbm_leaf12.csv) · [线上台账](../results/submissions/online_submissions.json)

混合双周期底座与小样本 LightGBM 将 5–8 月硬断崖代理均分从 145.12 提高到 148.70，7 个周滑窗从 150.75 提高到 151.92。Bad Day Rate 分别从 22.23% 降至 19.92%、从 17.45% 降至 16.33%。这次线上结果表明，两组历史代理指标的改善未转化为更高的 9 月竞赛分。 [完整实验](stage4_experiments.md)

旧 LightGBM 配置在 120 行单跨度对照中输出常数，在 Stage 3 实际的 3,720 行多跨度输入中正常分裂。Stage 4 的树参数覆盖单独用于专项审计。Stage 3、Stage 3.5 继续用原始配置复跑。 [Stage 4 LightGBM 配置](../configs/stage4_lightgbm.json)
