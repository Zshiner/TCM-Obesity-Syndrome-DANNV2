<div align="center">

# TCM-Obesity-Syndrome-DANNV2

**基于分布感知算法的低算力场景肥胖症可解释性智能辨证研究**

[English](README.md) · 简体中文

[![License: MIT | CC BY 4.0](https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY%204.0-blue.svg)](docs/LICENSE-results.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](environment/environment.md)
![Paper under review](https://img.shields.io/badge/paper-under%20review-lightgrey.svg)

</div>

本仓库是上述论文的复现包。论文把分布感知网络 **DANNV2-beta** 与 11 种模型放在同一协议下比较，任务是肥胖症中医证素的多标签辨识。预训练基础模型性能优异，但显存需求较大。经典机器学习模型计算开销低，但辨证性能不足。通用领域大语言模型辨证性能有待提升且有隐私泄露风险。本研究探索低算力条件下肥胖症的可信与可解释辨证，在降低部署条件的同时，趋近预训练基础模型的预测性能。

**病案数据不随论文及本仓库公开。** 数据概况见 [docs/data.md](docs/data.md)。

```mermaid
flowchart LR
    A["1586 例肥胖症<br>中医文献病案"] --> B["按发表年份划分<br>训练 1278 例 · 外部测试 308 例"]
    B --> C["12 种模型<br>嵌套交叉验证 5 × 3 · 5 个随机种子"]
    C --> D["评价<br>分类性能 · 概率校准 · 临床效用<br>计算开销 · 可解释性"]
```

## 主要结果

时间外部测试集（308 例，11 个证素）上：

- DANNV2-beta 的 Macro-F1 为 0.784，TabICL 与 TabPFN v3 为 0.802 与 0.796，经 Holm 法校正后差异均无统计学意义。
- DANNV2-beta 的 Brier 分数为 0.082，与 TabICL 的差异无统计学意义，比经典机器学习模型低 36% 至 47%。3 种大语言模型召回率高但精确率低。
- 在 0.10 至 0.85 的阈值概率范围内，DANNV2-beta 在全部 11 个证素上的净获益均高于全判阳性与全判阴性两种策略，平均为 0.218。
- DANNV2-beta 整批推理折合单例 0.11 ms，较 TabICL 与 TabPFN v3 均降低 99.9%，训练峰值显存 356 MB，分别降低 97% 与 94%。预测依据基本符合中医辨证理论。

12 种模型的完整数值见 [论文表 3 至表 5](results/paper_tables.md)。

## 快速上手

**核对仓库并重新排出论文表格**（只需 numpy、pandas，不需要病案数据）：

```bash
git clone https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2.git
cd TCM-Obesity-Syndrome-DANNV2
sha256sum -c --quiet docs/SHA256SUMS      # no output = every file is intact

pip install numpy pandas
python scripts/build_paper_tables.py      # last line 全部一致 = all checks pass
```

脚本重新排出论文表 3、表 4、表 5，由原始 P 值复算 Holm 校正，并核对正文引用的派生数字。

**用公开的最终模型预测**（需要 scikit-learn 1.8.0，模型按此版本保存）：

```bash
curl -LO https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/download/v1.0/decision_tree_seed0.joblib
python models/predict_example.py --model decision_tree_seed0.joblib --cases cases.csv --out pred.csv
```

`cases.csv` 每行一例，列名为 [特征字典](experiment/feature_dictionary.csv) 中 348 个特征的名称。输出每例 11 个证素的概率，以及按论文部署阈值得到的判定。DANNV2-beta 与 RealMLP 另需 torch。详见 [models/README.md](models/README.md)。

## 包含与不包含的内容

| 包含 | 位置 |
|---|---|
| 实验定义、搜索空间、提示词、最终参数、部署阈值 | [`experiment/`](experiment/) |
| 论文表 3 至表 5、图 3 至图 7 的数值，成对检验 | [`results/`](results/) |
| 12 种模型在外部测试集上的预测概率 | [`predictions/`](predictions/) |
| 5 种模型 × 5 个随机种子的最终模型 | [Release v1.0](https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/tag/v1.0) |
| DANNV2-beta 源码 | [`dannv2_beta/`](dannv2_beta/) |

不包含：

- 病案数据。外部测试集的逐例真实标签也不单独提供。
- 内含训练病案的 K 近邻与 3 种预训练基础模型的最终模型。
- 实验框架 TCMHUBD。

论文每个图表对应哪个文件、逐文件清单与各项口径见 [docs/contents.md](docs/contents.md)。

## 目录结构

```
experiment/     实验定义、搜索空间、大语言模型提示词、特征字典、最终参数、部署阈值
results/        论文各图表背后的数值与成对检验
predictions/    外部测试集预测概率：12 种模型 × 5 个随机种子 × 308 例 × 11 个证素
models/         最终模型清单（含 SHA-256）与调用示例
dannv2_beta/    DANNV2-beta 源码与特征权值代码
environment/    硬件、依赖版本、预训练权重的 SHA-256
scripts/        build_paper_tables.py，重排论文表格并核对数字
docs/           内容与论文对照、数据说明、结果许可、SHA256SUMS
```

## 引用

论文在审。发表之前请引用本仓库：

```bibtex
@misc{zhao2026dannv2obesity,
  title        = {Interpretable Intelligent Syndrome Differentiation for Obesity in Low-computing-power
                  Scenarios Based on a Distribution-aware Algorithm},
  author       = {Zhao, Zongyao and Li, Yun and Tang, Liling and Wang, Yajun and Huang, Siqin and
                  Tang, Nianzhen and Tang, Yong and Zhou, Xuezhong},
  year         = {2026},
  howpublished = {\url{https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2}}
}
```

## 许可证

代码按 MIT 许可发布，见 [LICENSE](LICENSE)。结果与模型按 CC BY 4.0 发布，适用范围见 [docs/LICENSE-results.md](docs/LICENSE-results.md)。第三方软件与预训练权重（TabPFN v3、TabICL、TabDPT、pytabkit）不随本仓库分发，各按其发布方的许可使用。
