# 技术来源与第三方许可

- **CP Features、CP-OLS** 基于 ChuanyuXue 公布的日期距离、周期率、交互特征和 OLS 方法重新实现，加入起报截止日屏蔽、稀疏期回填和可验证部署。上游仓库未公示许可证。交付包含项目自有实现，未附原始 notebook 或重新授权上游材料。[ChuanyuXue 原方案](https://github.com/ChuanyuXue/The-Purchase-and-Redemption-Forecast-Challenge-baseline)
- **CP-iTransformer** 借鉴 Liu 等（ICLR 2024）的变量 token，把已知日历作为未来 token，并拟合项目对数残差。上游 MIT 声明随附。[论文](https://arxiv.org/abs/2310.06625) · [代码](https://github.com/thuml/iTransformer)
- **NLinear** 按 Zeng 等（AAAI 2023）的末值归一化直接多步方法实现。上游许可证为 Apache-2.0。[论文](https://doi.org/10.1609/aaai.v37i9.26317) · [代码与许可证](https://github.com/cure-lab/LTSF-Linear)
- **MiniSOFTS** 借鉴 Han 等（NeurIPS 2024）的 Series-Core Fusion，并使用项目自己的均值共享核心。上游 MIT 声明随附。[论文](https://arxiv.org/abs/2404.14197) · [代码](https://github.com/Secilia-Cxy/SOFTS)
- **CatBoost** 和 **LightGBM** 通过安装依赖调用。CatBoost 为 Apache-2.0，LightGBM 为 MIT。库的许可证随其发行包提供。[CatBoost 论文](https://papers.neurips.cc/paper/7898-catboost-unbiased-boosting-with-categorical-features) · [CatBoost 代码](https://github.com/catboost/catboost) · [LightGBM 论文](https://papers.neurips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree) · [LightGBM 代码](https://github.com/microsoft/LightGBM)

历史 V1 的复现仅保留了项目已公开的 TNE 赎回列和由方法重建的实现。原始私人归档及竞赛数据由其原有访问条款约束。
