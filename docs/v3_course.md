# 课程作业 · 资金流入流出预测

使用 Python 3.13.5，CPU 训练。在解压目录中执行以下命令。首次运行需要安装依赖，后续只需运行第二条命令。每次指定新的输出目录。

```bash
python -m pip install -r requirements-v3.txt
python -m experiments.v3_course --raw "Purchase Redemption Data" --out run_v3
```

原始数据目录需包含 user_balance_table.csv、mfd_day_share_interest.csv、mfd_bank_shibor.csv。包内不含原始流水、旧模型权重、预测表或评分。若路径不同，请改动 --raw。Windows 可以将压缩包解压到较短目录。

## 预测原理

从原始流水按天聚合金额、人数、余额，加入当时可用的收益率与银行利率。每个起点从头拟合带工作日发薪特征的 Huber 回归，仅对新增特征进行 Ridge 正则化。按已完成月折选择系数。普通日期的申购融合 90% 回归与 10% 神经模型，节假日、调休日及假期邻近日期保留回归预测。神经模型为 iTransformer 和 MLP，每种训练五个种子。赎回由 CatBoost、LightGBM、NLinear 和 MiniSOFTS 等权融合，再按历史相似假期校准。

作业主选为 `run_v3/submissions/course_issued_squared.csv`。只用历史预测和普通工作日的实际金额，每月找出赎回相对低估最大的一天，以星期的众数和倒数周序的中位数外推峰值日期。按过去每次起报当时预测的日期计算对数误差平方，搜索同星期窗口、统计量、收缩和上限。即使错过真实峰值也会将预测日期的错误计入。该分支没有使用 IPO 日期标签。它是看过初轮历史误差后增加的探索方案。业务解释为预测赎回峰值，不能证明 IPO 因果关系。

对照 `course_history_balanced.csv` 利用原 v3 的四个历史事件标签，依据已结束月份最后一次事件的星期和倒数周序预测日期。用同星期参照估计幅度，按月折绝对对数误差自动选择收缩和上限。每种窗口与统计量的并列最优倍率取中位数，再跨 27 组取中位数。`course_detected_balanced.csv` 使用检测的历史极大值校准幅度，有高估风险。关闭峰值调整的对照为 `course_history_off.csv`。规则和搜索空间是人工设计，峰值样本极少。

## 输出核对

每份提交文件按分取整，无表头，30 行。manifest.csv 记录去重后的文件名与 SHA256。daily.csv 保存逐折预测，parameters.csv 保存调参和并列范围，events.csv 保存历史事件，sensitivity.csv 保存移除一个调参月份的结果。training 目录保存各折的模型分量。不同环境的浮点计算可能出现差异。历史模型定义和日历复用 fund-flow-forecast 仓库，CPU 重训不会逐字节复原旧 GPU 和冻结提交。
