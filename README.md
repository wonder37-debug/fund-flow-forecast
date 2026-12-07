# CAHE 课程交付版

CAHE（Calendar-Aware Heterogeneous Ensemble）预测 2014 年 9 月 1–30 日的每日申购、赎回总额。冠军提交的用户报告天池成绩为 **157.1242**。[提交原件](release/final_mech1_neural_pair_P10.csv)

## 运行

在 Windows/Linux x64 的 Python 3.13.5 环境中运行。依赖文件使用 CPU 版 PyTorch。

```bash
python -m pip install -r requirements.txt
python main.py
python main.py --validate
python main.py --mode model --output outputs/model.csv
```

将原始 `user_balance_table.csv`、`mfd_day_share_interest.csv`、`mfd_bank_shibor.csv` 和 `comp_predict_table.csv` 放到 `data/raw/`，或传入 `--data`。真实样例包含 9 月前 3 天，用于核对日期和列序，模型生成完整 30 天。用户画像表的主键为 `user_id`，本项目按日汇总，画像列未入模。原始数据需单独取得，必要权重已随分支交付。[天池数据集](https://tianchi.aliyun.com/dataset/13319)

- **默认模式**从原始数据重拟合 CP-OLS、重载两类五种子神经权重并推理。核对申购中间值后恢复原提交的数值精度。以冻结的 V1 等权 TNE 赎回整数为输入，从日表重算 WHC 和最终融合。输出 `outputs/comp_predict_table.csv`，生成文件通过冠军 SHA256 和字节校验后才写出。
- **`--mode model`**直接使用申购模型的推理值，并从原始数据按固定配置重拟合 TNE 四个成员，执行原同构假期校准、取整及 WHC。原 V1 提交没有留存权重，重拟合结果存在差异。该模式生成独立预测文件，157.1242 只归属于冻结原件。
- **`--validate`**使用 8 月起报权重并在其截止日重拟合 TNE，再对比星期均值。验证标签只用于计算误差，额外将验证期申赎与利率乘 7，检查各分支的预测或输入保持一致。

输出为 ASCII（兼容 UTF-8）、逗号分隔、LF、无表头，列序为 `YYYYMMDD,申购,赎回`。金额以分计，保留冠军原件中的小数。SHA256 为 `98e645b44519404a2790536519a61a74327971aa92d3b6aae7a2f96fe759138a`。

## 代码与模型配置

- `cahe/data.py` 检查流水的 `user_id + report_date` 唯一键、日期连续性和金额，再按日聚合申赎、渠道、余额及用户数。收益率和 Shibor 按日期左连接并仅向前填充。历史交易覆盖 2013-07-01 至 2014-08-31，共 427 天。
- `cahe/cp.py` 包含 CP Features、P24/R19 特征列表及 CP-OLS。CP-OLS 从 2014-04-01 起拟合至起报日前一天。普通日期的申购按 90% CP-OLS、5% CP-iTransformer、5% CP-MLP 加权，9 月 3–11 日和 28–30 日保留 CP-OLS。
- `cahe/neural.py` 使用起报前的历史业务和宏观变量、已知日历与 CP Features 直接预测 30 天对数修正。CP-iTransformer 使用 28 天输入、16 维、1 层 2 头独立申购子网。CP-MLP 使用 56 天输入和 16 维共享网络，两者共用 56 天归一化尺度。冻结训练选择 80 步 checkpoint，训练使用 AdamW（学习率 0.001、weight decay 0.01、Huber delta 0.25、batch 32、梯度裁剪 1 及余弦调度）。各自的种子为 42、1024、2024、77、314。权重包包含 9 月部署和 8 月验证各十份 checkpoint，并省去独立 iTransformer 的赎回子网。[原 checkpoint 指纹](weights/source_sha256.json)
- `cahe/tne.py` 包含 CatBoost、LightGBM、NLinear、MiniSOFTS 四个等权赎回成员，种子 42。树模型从 2014-03-01 起拟合，神经成员使用 2014-01-01 起的 28→30 天窗口。TNE 继承 V1 同构假期和周日调休校准（权重 0.55）。WHC 再对星期一至五的放假日取 25% TNE 和 75% 历史倍率估计，使用 28 天历史水平，9 月仅 8 日触发。
- `release/components.tsv` 保存冻结中间量。CP-OLS 与 WHC 前的 TNE 分别来自 `main` 上 `results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv` 的申购、赎回列。18 个普通日的神经组合值来自 `results/metrics/deep_closeout/ensemble_daily.csv` 的 `pair` 申购列。中间量补偿数值平台造成的末位差异，完整融合及 WHC 仍由代码计算。

## 课程验证

指导书第 5 页要求日表、星期均值基线、机器学习模型、时间切分、两项目标相对误差及合规 CSV。按截至 2014-07-31 的历史拟合，验证 2014-08-01 至 08-30 的 30 天。指标为 `mean(|预测−真实| / max(|真实|, 1))`，加权申购 45%、赎回 55%。

| Windows CPU 实跑 | 申购相对误差 | 赎回相对误差 | 加权相对误差 |
| --- | ---: | ---: | ---: |
| 星期均值 | 15.5284% | 18.7339% | 17.2914% |
| CAHE 全模型 | 13.4433% | 18.4135% | 16.1769% |

验证表衡量 8 月历史误差。9 月线上成绩归属于对应提交，9 月逐日真值未参与复现。

## 开源方法与署名

CP Features、CP-OLS 借鉴 ChuanyuXue 的公开竞赛方案，项目复现其特征和 OLS 方法并加入按起报日屏蔽未来标签、周期率回填和可核验部署。五种子深度分支、日期融合和 WHC 属于项目后续工作。MiniSOFTS 是借鉴 Series-Core Fusion 的轻量实现。[ChuanyuXue 原方案](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline) · [模型引用与许可证](NOTICE.md)
