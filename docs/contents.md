# 仓库内容与论文对照

本仓库是论文《基于分布感知算法的低算力场景肥胖症可解释性智能辨证研究》的复现包。病案数据不随论文及本仓库公开。

## 论文图表与文件

| 论文 | 文件 |
|---|---|
| 表 1　超参数搜索空间 | [`experiment/table1_search_space.csv`](../experiment/table1_search_space.csv) |
| 表 2　大语言模型提示词 | [`experiment/table2_llm_prompt.txt`](../experiment/table2_llm_prompt.txt) |
| 表 3　各证素统计，2.1 节的例数与缺失数 | [`results/table3_data_description.csv`](../results/table3_data_description.csv) |
| 表 3、表 4、表 5 排版后的样子 | [`results/paper_tables.md`](../results/paper_tables.md) |
| 表 4、表 5 与正文引用的分类指标、Brier 分数 | [`results/metrics_by_seed.csv`](../results/metrics_by_seed.csv) |
| 模型间差异有无统计学意义 | [`results/pairwise_tests_holm.csv`](../results/pairwise_tests_holm.csv) |
| 图 3　校准曲线 | [`results/fig3_calibration_bins.csv`](../results/fig3_calibration_bins.csv) |
| 图 4　决策曲线，2.4 节的平均净获益 | [`results/fig4_decision_curves.csv`](../results/fig4_decision_curves.csv) |
| 图 5　各证素 F1 | [`results/fig5_f1_by_element.csv`](../results/fig5_f1_by_element.csv) |
| 图 6　计算开销 | [`results/fig6_computational_cost.csv`](../results/fig6_computational_cost.csv) |
| 图 7　各证素正向贡献前 5 位的症状 | [`results/fig7_top5_symptoms.csv`](../results/fig7_top5_symptoms.csv) |

图 1 是研究流程图，没有数据文件。图 2 与正文的平均症状数、症状频次分段、胸部胀闷在痰证病案中的占比由病案数据直接统计，病案数据不公开，这几处不能由本仓库复算。

## 逐目录清单

| 路径 | 内容 |
|---|---|
| `experiment/experiment_definition.py` | 实验定义：数据接口、各模型的数据处理步骤、验证方案与指标 |
| `experiment/table1_search_space.csv` | 各模型的搜索空间与固定参数 |
| `experiment/table2_llm_prompt.txt` | 3 种大语言模型共用的提示词，`{病例文字}` 处换成该病例记载为阳性的表现 |
| `experiment/feature_dictionary.csv` | 348 项特征与 11 项证素的名称、类型和编码 |
| `experiment/final_params.csv` | 各随机种子最终模型的参数 |
| `experiment/deployment_thresholds.csv` | 各随机种子的部署阈值。“全局阈值”只用于外部测试集的 Micro-F1 |
| `results/metrics_by_seed.csv` | 12 种模型的 11 项指标：交叉验证与外部测试集，5 个种子的取值、均值、标准差，以及外部测试集的 95% 区间 |
| `results/pairwise_tests_holm.csv` | 外部测试集上 12 种模型的全部两两比较，每项指标 66 对：差值、95% 区间、原始 P 值、Holm 校正后的 P 值 |
| `results/fig3_calibration_bins.csv` | 12 种模型、11 个证素、10 个等宽分箱的平均预测概率与实际阳性比例 |
| `results/fig4_decision_curves.csv` | 12 种模型、11 个证素在阈值概率 0.01 至 0.90（图 4 的作图范围）的净获益，以及全判阳性、全判阴性两种策略。论文的平均净获益取 0.10 至 0.85 |
| `results/fig5_f1_by_element.csv` | 12 种模型在外部测试集上各证素的 F1 |
| `results/fig6_computational_cost.csv` | 9 种本地部署模型的训练与推理开销。没有测得的格子为空，原因写在“说明”列 |
| `results/fig7_top5_symptoms.csv` | DANNV2-beta、随机森林、TabICL 各证素正向贡献前 5 位的症状 |
| `results/fig7_weights_dannv2_beta.csv` | DANNV2-beta 的特征权值，全部特征 × 11 个证素 |
| `results/fig7_shap_random_forest.csv`、`results/fig7_shap_tabicl.csv` | 随机森林与 TabICL 的 SHAP 值在外部测试集上的带符号均值，348 项特征 × 11 个证素 |
| `predictions/` | 12 种模型在外部测试集上的逐例预测概率与判定 |
| `models/` | 最终模型的清单、说明与调用示例，模型文件在 GitHub Release |
| `dannv2_beta/` | DANNV2-beta 源码与特征权值的计算代码 |
| `environment/` | 硬件、依赖版本、预训练权重的校验值 |
| `scripts/build_paper_tables.py` | 重新排出表 3 至表 5，并核对正文引用的派生数字 |
| `docs/` | 本文件、数据说明、结果与模型的许可、全部文件的 SHA-256 |

## 指标与口径

- **指标**：主指标 Macro-F1，Brier 分数，以及 Macro-Precision、Macro-Recall、Micro-F1、Sample-F1、Subset accuracy、Hamming loss、LRAP、Macro-AUROC 与 Macro-AUPRC。
- **均值与标准差**：均为 5 个随机种子之间的。标准差只反映换种子带来的波动，不是置信区间。
- **阈值**：交叉验证用嵌套阈值，外部测试集用部署阈值，外部测试集的 Micro-F1 用全局阈值。大语言模型不选阈值，取模型自己的判定。
- **成对检验**：患者级成对 bootstrap，重抽样 10000 次，每项指标内的 66 对比较按 Holm 法校正。差值的 95% 区间没有作多重比较校正，有无差异以校正后的 P 值为准。
- **可解释性**：均用随机种子 0 的最终模型。参照样本为全部症状取阴性，年龄、病程取训练集中位数，性别取训练集众数。
  - DANNV2-beta：积分梯度法。对训练好的模型，从参照样本到病例沿特征编码路径分 1024 步累加梯度，得到逐例权值，再在全部 1586 例上汇总，单位为对数几率。算法见 `dannv2_beta/dannv2_weights.py` 的说明。
  - 随机森林：TreeSHAP。TabICL：KernelSHAP，采样数取默认值，不加 L1 正则。两者都在外部测试集 308 例上计算，单位为概率。
  - 三种模型的数值定义不同，只在同一模型内比较大小。

## 本仓库可以做什么

| 目的 | 需要 | 做法 |
|---|---|---|
| 查看论文每个图表背后的数值 | 无 | 见上面两张表 |
| 重排表 3 至表 5，复算 Holm 校正与正文派生数字 | numpy、pandas | `python scripts/build_paper_tables.py` |
| 用最终模型预测新病例 | scikit-learn 等 | 见 [`models/README.md`](../models/README.md) |
| 在自己的数据上训练 DANNV2-beta | torch | 见 [`dannv2_beta/SOURCE.md`](../dannv2_beta/SOURCE.md) |

由预测概率重新计算分类指标需要逐例真实标签，本仓库不单独提供。从头重跑实验需要病案数据，不公开。

## 不包含的内容

| 内容 | 原因 |
|---|---|
| 病案数据 | 不公开 |
| 外部测试集的逐例真实标签 | 不单独提供。结合公开的预测概率与结果数值可以推算，其中不含病例特征 |
| K 近邻与 3 种预训练基础模型的最终模型 | 模型内含训练病案，见 [`models/README.md`](../models/README.md) |
| 实验框架 TCMHUBD | 课题组自研，不随本仓库发布 |
| 预训练权重 | 请从发布方获取 |
