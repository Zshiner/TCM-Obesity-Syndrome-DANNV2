<div align="center">

# TCM-Obesity-Syndrome-DANNV2

**基于分布感知算法的低算力场景肥胖症可解释性智能辨证研究**

[English](README.md) · 简体中文

[![License: MIT | CC BY 4.0](https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY%204.0-blue.svg)](docs/LICENSE-results.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](environment/environment.txt)
![Paper under review](https://img.shields.io/badge/paper-under%20review-lightgrey.svg)

</div>

本仓库是上述论文的复现包。论文把分布感知网络 **DANNV2-beta** 与 11 种模型放在同一协议下比较，任务是肥胖症中医证素的多标签辨识。TabPFN 等预训练表格基础模型性能优异，但显存需求大。经典机器学习模型开销低，但辨证性能不足。通用大语言模型还有隐私泄露风险。本研究探索低算力条件下肥胖症的可信与可解释辨证，在降低部署条件的同时，趋近预训练基础模型的预测性能。

仓库包括实验定义、全部实验结果、外部测试集预测概率、可解释性结果和 DANNV2-beta 源码，25 个最终模型放在 [Release v1.0](https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/tag/v1.0) 附件里。**仓库不含任何病案级数据。**

```mermaid
flowchart LR
    A["1586 例肥胖症<br>中医文献病案"] --> B["按发表年份划分<br>训练 1278 例 · 外部测试 308 例"]
    B --> C["12 个学习器<br>嵌套交叉验证 5 × 3 · 5 个种子"]
    C --> D["五方面评价<br>分类性能 · 概率校准 · 临床效用<br>计算开销 · 可解释性"]
```

## 主要结果

时间外部测试集（308 例，11 个证素）上：

- TabICL 与 TabPFN v3 的 Macro-F1 最高，为 0.802 与 0.796。DANNV2-beta 以 0.784 居第三，与二者的差异无统计学意义。
- DANNV2-beta 的 Brier 分数为 0.082，与 TabICL 的差异无统计学意义，比经典机器学习模型低 36% 至 47%。3 种大语言模型召回率高但精确率低。
- 在 0.10 至 0.85 的阈值概率范围内，11 个证素的平均净获益 DANNV2-beta 为 0.218，仅次于 TabICL 的 0.222。
- DANNV2-beta 整批推理折合单例 0.11 ms，较 TabICL 与 TabPFN v3 均降低 99.9%，训练峰值显存 356 MB，分别降低 97% 与 94%。预测依据基本符合中医辨证理论。

12 个学习器的完整结果（含种子间标准差、bootstrap 95% 区间与 Holm 校正的成对检验）见 [表 2](results/表2_总体性能_外部测试集.md) 和 [研究设计与结果](docs/study.md)。

## 快速上手

**核对仓库并重新排出论文表格**（只需 numpy、pandas，不需要病案数据，几秒钟）：

```bash
git clone https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2.git
cd TCM-Obesity-Syndrome-DANNV2
sha256sum -c --quiet docs/SHA256SUMS      # no output = every file is intact

pip install numpy pandas
python scripts/build_paper_tables_v4.py --summary bishan_tizhong/results/summary --out rebuilt \
    --label-term 证素 --explain bishan_tizhong/explain --reference dannv2_beta
```

运行结束时输出 `全部一致`，`rebuilt/主结果/` 与仓库的 `results/` 逐文件内容相同。

**用公开的最终模型预测**（需要 scikit-learn 1.8.0，模型按此版本保存）：

```bash
curl -LO https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/download/v1.0/decision_tree_seed0.joblib
python models/predict_example.py --model decision_tree_seed0.joblib --cases cases.csv --out pred.csv
```

`cases.csv` 每行一例，列名为 [数据字典](bishan_tizhong/data/数据字典.csv) 中 348 个特征的名称。输出每例 11 个证素的概率，以及按论文部署阈值得到的判定。DANNV2-beta 与 RealMLP 另需 torch。详见 [models/README.md](models/README.md)。

## 复现论文

| 层次 | 能做什么 | 需要什么 | 说明 |
|---|---|---|---|
| 查看 | 查看全部表格、预测、逐折记录与每次调参试验 | 无 | [不需要数据就能做的](docs/reproduce.md#不需要数据就能做的) |
| 重排 | 由汇总重新排出论文表格并重跑一致性核对 | numpy、pandas | [快速上手](#快速上手) |
| 重新预测 | 用最终模型预测外部测试集并复算全部指标 | 病案数据 | [models/README.md](models/README.md) |
| 重训 | 重训 DANNV2-beta，或完整重跑整个实验 | 病案数据、显卡、TCMHUBD 框架 | [申请到数据后能做的](docs/reproduce.md#申请到数据后能做的) |

`docs/` 与 `models/` 下的说明均为中文。

病案数据与 TCMHUBD 实验框架可向通讯作者申请。用公开的最终模型重新预测，在训练用的服务器上逐位一致。换到其他设备，树模型仍逐位一致，DANNV2-beta 与 RealMLP 的概率差不超过 10⁻⁶，判定不变。换一张显卡重训会得到略有不同的模型，与论文差多少已经实测，见 [复现预期](docs/reproduce.md#复现预期)。

Decision Tree、Random Forest、Extra Trees、DANNV2-beta、RealMLP 的最终模型 5 个种子全部公开。KNN 与 TabPFN v3 的模型文件存有全部训练病案，不公开。TabICL、TabDPT 与三种大语言模型没有模型文件。12 个学习器的外部测试集预测概率都在 `predictions/`。详见 [docs/reproduce.md](docs/reproduce.md)。

## 目录结构

```
results/          论文表 0–5、逐种子长表、成对检验、计算开销、部署阈值、作图数据、可解释性
predictions/      外部测试集预测概率：12 个学习器 × 5 个种子 × 308 例 × 11 个证素
models/           最终模型清单（含 SHA-256）、调用示例、导出核对与换显卡重训对比
dannv2_beta/      DANNV2-beta 源码与校验值
bishan_tizhong/   实验运行目录（不含病案）：实验定义、锁文件、360 个分片、调参记录、开销、大模型调用流水
scripts/          build_paper_tables_v4.py：由汇总排出 results/ 并做核对
environment/      硬件、依赖版本、预训练权重的 SHA-256
docs/             研究设计与结果、复现与公开范围、结果与模型的许可、SHA256SUMS
```

## 引用

论文审稿中，发表前请引用本仓库：

```bibtex
@misc{zhao2026dannv2obesity,
  title        = {Interpretable Intelligent Syndrome Differentiation for Obesity in Low-computing-power
                  Scenarios Based on a Distribution-aware Algorithm},
  author       = {Zhao, ZongYao and Li, Yun and Tang, LiLing and Wang, YaJun and Huang, SiQin and
                  Tang, NianZhen and Tang, Yong and Zhou, XueZhong},
  year         = {2026},
  howpublished = {\url{https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2}}
}
```

## 许可证

代码（`dannv2_beta/`、`scripts/`、`models/predict_example.py` 与 `bishan_tizhong/` 下的 `.py` 文件）采用 MIT 许可，见 [LICENSE](LICENSE)。结果与模型（`results/`、`predictions/`、`bishan_tizhong/` 下的结果文件，以及 Release 里的模型文件）采用 CC BY 4.0，见 [docs/LICENSE-results.md](docs/LICENSE-results.md)。第三方软件与预训练权重（TabPFN v3、TabICL、TabDPT、pytabkit）不随本仓库分发，各按其发布方的许可使用。
