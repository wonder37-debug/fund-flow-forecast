# 资金流入流出预测（CAHE 课程交付包）

本交付包为阿里云天池《资金流入流出预测》课程大作业的可运行代码、模型权重与最终提交文件。最终模型为 **CAHE（Calendar-Aware Heterogeneous Ensemble，日历感知异构集成）**，2014 年 9 月 1--30 日预测结果的天池测评成绩为 **157.1242**（累计提交 22 次，最终提交时间 `2026-12-08 08:54:50`）。

完整研究过程中的多阶段历史实验、消融数据与分析文档存放于 GitHub 仓库：<https://github.com/wonder37-debug/fund-flow-forecast>。

## 模型结构

- **申购预测**：由 **CP-OLS**（日历与周期特征增强普通最小二乘回归）作为主干，结合 5 种子 **CP-iTransformer**（独立申购子网，28 天历史窗口）与 **CP-MLP**（56 天历史窗口）的对数残差预测。法定假日、调休工作日及节前后各 3 天（9 月共 12 天）保留 CP-OLS，其余 18 个普通日按 90% CP-OLS、5% CP-iTransformer、5% CP-MLP 加权融合。
- **赎回预测**：由 **TNE（Tree--Neural Ensemble）** 对 CatBoost、LightGBM、NLinear 与 MiniSOFTS 四类模型各取 25% 等权集成，再通过 **WHC（Weekday Holiday Calibration）** 仅对工作日法定假日按 25% TNE 与 75% 历史假日水平估计融合。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `main.py` | 模型预测、神经网络训练、历史验证与历史提交复现入口 |
| `cahe/` | 核心模块：`data.py`（日级聚合与基线）、`calendar.py`（法定日历）、`cp.py`（CP Features 与 CP-OLS）、`neural.py`（CP-iTransformer / CP-MLP 训练与推理）、`tne.py`（TNE 与 WHC） |
| `cahe/holiday_calendar.json` | 2013--2014 年法定节假日与调休配置 |
| `weights/purchase.pt` | 已训练的 5 种子申购神经网络权重（覆盖 2014-08 与 2014-09 起报日） |
| `release/final_mech1_neural_pair_P10.csv` | 已归档的 157.1242 分天池提交文件（只读保留） |
| `release/components.tsv` | `release` 模式复现原提交所需的中间预测分量 |
| `requirements.txt` | Python 依赖清单 |
| `NOTICE.md`、`licenses/` | 开源参考来源与第三方许可证 |

## 环境安装与原始数据放置

推荐使用 Python 3.13（兼容 Python 3.11+）。依赖文件默认安装 CPU 版 PyTorch（如需 GPU 加速，可替换为对应 CUDA 版本的 PyTorch）：

```bash
python -m pip install -r requirements.txt
```

从 [天池公开数据集](https://tianchi.aliyun.com/dataset/13319) 下载原始 CSV 文件，将以下四个文件放置于 `data/raw/` 目录（也可通过 `--data` 参数指定其他路径）：

- `data/raw/user_balance_table.csv`
- `data/raw/mfd_day_share_interest.csv`
- `data/raw/mfd_bank_shibor.csv`
- `data/raw/comp_predict_table.csv`

## 运行命令

1. **独立模型预测（默认 `model` 模式）**：加载已有神经网络权重 `weights/purchase.pt`，重新拟合 CP-OLS 与 TNE 并执行 WHC，独立生成 2014 年 9 月预测结果：

   ```bash
   python main.py
   ```

   默认输出至 `outputs/cahe_model_forecast.csv`。

2. **从原始数据重新训练神经网络并预测（`train` 模式）**：默认起报日为 `2014-09-01`，从头训练 5 种子 CP-iTransformer 与 CP-MLP（每种子 80 步，保存新权重至 `outputs/trained_purchase_2014-09-01.pt`）并生成独立预测：

   ```bash
   python main.py --mode train --output outputs/cahe_trained_forecast.csv
   ```

   也可通过 `--issue-date 2014-08-01` 仅使用截至 2014-07-31 的历史数据重新训练 8 月验证权重，再用 `--validate` 加载评估：

   ```bash
   python main.py --mode train --issue-date 2014-08-01
   python main.py --validate --weights outputs/trained_purchase_2014-08-01.pt
   ```

3. **2014 年 8 月历史验证与防泄漏检查（`--validate`）**：以 2014-07-31 为起报截止日，验证 2014-08-01 至 2014-08-30（30 天），对比 B3 最近 28 日同星期均值、4 月起同星期均值与 CAHE 全模型，并执行验证期 7 倍数据扰动检查：

   ```bash
   python main.py --validate
   ```

   在原始天池数据上的实测验证结果如下：

   | 模型 | 申购 MAPE | 赎回 MAPE | 加权 MAPE |
   | --- | ---: | ---: | ---: |
   | B3 最近 28 日同星期均值 | 12.6088% | 19.8618% | 16.5979% |
   | 4 月起同星期均值 | 15.5284% | 18.7339% | 17.2914% |
   | CAHE 全模型（重拟合 TNE） | 13.4433% | 18.4129% | 16.1766% |

4. **精确复现原始高分提交（`release` 模式）**：实时校验 CP-OLS 与申购神经推理后，结合 `release/components.tsv` 与 WHC 精确复现 157.1242 提交文件：

   ```bash
   python main.py --mode release
   ```

   默认输出至 `outputs/cahe_release_repro.csv`。

## 输出格式与成绩说明

- **输出文件格式**：无表头、LF 换行的三列逗号分隔 CSV（`YYYYMMDD,申购,赎回`），覆盖 20140901 至 20140930 连续 30 天，金额单位为分。
- **成绩说明**：157.1242 分对应已归档的 `release/final_mech1_neural_pair_P10.csv`；默认 `model` 模式与 `train` 模式独立生成的新文件均保存在 `outputs/` 下，未单独提交天池测评。

## 开源参考与许可

CP Features 与 CP-OLS 借鉴 [ChuanyuXue 开源参考方案](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline)；神经网络分支参考 [iTransformer](https://github.com/thuml/iTransformer)、[NLinear](https://github.com/cure-lab/LTSF-Linear) 与 [SOFTS](https://github.com/Secilia-Cxy/SOFTS)。详细出处与第三方许可证见 [NOTICE.md](NOTICE.md) 及 `licenses/`。
