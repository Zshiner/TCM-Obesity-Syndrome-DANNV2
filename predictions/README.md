# 外部测试集预测概率

`external_test_predictions.csv`：12 种模型 × 5 个随机种子 × 308 例 × 11 个证素，共 203280 行。表里不含病例的特征，也不单独列出真实标签。

| 列 | 含义 |
|---|---|
| `case_id` | 外部测试集内的病例序号 0–307 |
| `learner` | 模型：knn、decision_tree、random_forest、extra_trees、dannv2_beta、realmlp、tabpfn_v3、tabicl、tabdpt、deepseek、glm、qwen |
| `seed` | 随机种子 0–4 |
| `label` | 证素 |
| `y_prob` | 该证素的预测概率 |
| `y_pred` | 判定。9 种使用训练数据的模型为“概率 ≥ 部署阈值”，阈值见 [`deployment_thresholds.csv`](../experiment/deployment_thresholds.csv)。3 种大语言模型为模型自己的判定，回答里选中的证素记 1 |

- 3 种大语言模型每例只调用一次，5 个种子共用同一回答，所以各种子的行相同。它们的 `y_prob` 是模型自报的置信度，没选中的证素记 0。
- 要逐位精确读数，请用 `pandas.read_csv(..., float_precision="round_trip")`。
