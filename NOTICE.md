# 技术来源与第三方许可

- **CP Features、CP-OLS**：基于 ChuanyuXue 公开的日期距离、周期率、交互特征与 OLS 方案重新实现，并补充了起报截止日屏蔽、逐起报日因果周期率计算与稀疏期回填。上游仓库未公示许可证，本交付包仅包含项目自行编写的实现代码，未附带上游 notebook。[ChuanyuXue 开源参考方案](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline)
- **CP-iTransformer**：借鉴 Liu 等（ICLR 2024）的变量 token 倒置注意力思路，结合未来已知日历 token 与对数残差预测实现。上游 MIT 许可证见 `licenses/iTransformer-LICENSE`。[论文](https://arxiv.org/abs/2310.06625) · [代码](https://github.com/thuml/iTransformer)
- **NLinear**：按 Zeng 等（AAAI 2023）的末值归一化直接多步线性方法实现。上游许可证为 Apache-2.0。[论文](https://doi.org/10.1609/aaai.v37i9.26317) · [代码](https://github.com/cure-lab/LTSF-Linear)
- **MiniSOFTS**：借鉴 Han 等（NeurIPS 2024）的 Series-Core Fusion 思想，采用均值共享核心轻量化实现。上游 MIT 许可证见 `licenses/SOFTS-LICENSE`。[论文](https://arxiv.org/abs/2404.14197) · [代码](https://github.com/Secilia-Cxy/SOFTS)
- **CatBoost 与 LightGBM**：通过标准依赖包调用。CatBoost 采用 Apache-2.0 许可，LightGBM 采用 MIT 许可，许可证随对应发行包提供。[CatBoost](https://github.com/catboost/catboost) · [LightGBM](https://github.com/microsoft/LightGBM)

赎回侧四模型集成（TNE）保留了已验证的组合结构与可独立重新拟合的实现；竞赛原始数据受天池平台原有使用条款约束，不包含在本交付包内。
