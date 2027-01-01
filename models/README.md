# 最终模型

每种模型、每个随机种子各有一个最终模型：用全部训练集按该种子选定的参数训练，论文外部测试集的结果就出自这些模型。公开的模型在 [GitHub Release v1.0](https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/tag/v1.0) 附件里，文件名、大小与 SHA-256 见 [`model_manifest.csv`](model_manifest.csv)。

| 模型 | 是否公开 | 说明 |
|---|---|---|
| 决策树、随机森林、ExtraTrees、RealMLP、DANNV2-beta | 公开，各 5 个种子，共 25 个文件 | 由实验保存的模型导出，参数没有改动 |
| K 近邻 | 不公开 | 模型文件里就是全部训练病案 |
| TabPFN v3、TabICL、TabDPT | 不公开 | 推理时以全部训练病案作为上下文，模型内含训练病案。TabICL 与 TabDPT 实验时没有保存模型文件 |
| DeepSeek-V4-Pro、GLM-5.3、Qwen3.8-Max | 没有模型文件 | 经厂商接口调用 |

全部 12 种模型在外部测试集上的预测概率都在 [`predictions/`](../predictions/)。

## 用法

```bash
python models/predict_example.py --model random_forest_seed0.joblib --cases cases.csv --out pred.csv
```

- `cases.csv` 每行一例，列名为 [`feature_dictionary.csv`](../experiment/feature_dictionary.csv) 里 348 个特征的名称，编码同该表。
- 输出每例 11 个证素的概率，以及按 [`deployment_thresholds.csv`](../experiment/deployment_thresholds.csv) 得到的判定。
- 需要 Python 3.12、scikit-learn 1.8.0、numpy、pandas、joblib。DANNV2-beta 与 RealMLP 另需 torch，RealMLP 还需 pytabkit 1.7.3。版本见 [`environment/`](../environment/)。
- 加载后在处理器上即可预测，不需要显卡。

## 与论文结果的一致性

在实验所用的服务器上，25 个公开模型对外部测试集的预测与论文的预测概率逐位一致。换到其他设备，3 种树模型仍逐位一致，DANNV2-beta 与 RealMLP 的概率差不超过 10⁻⁶，判定不变。各文件的数值见清单最后两列。
