# 复现与公开范围

本仓库各目录的内容、公开了哪些最终模型、不需要数据和申请到数据后各能做什么、换环境重训与论文的差别，以及没有公开的内容。研究设计与主要结果见 [`study.md`](study.md)，仓库首页见 [`README.zh-CN.md`](../README.zh-CN.md)。

文中命令都在仓库根目录执行。

## 仓库内容

**本仓库不含任何病案级数据。** 病案数据可向通讯作者发邮件申请。

| 目录 | 内容 |
|---|---|
| [`results/`](../results/) | 论文用的表 0–5、逐种子长表、成对检验全表、计算开销、部署阈值、最终模型参数、作图数据（校准曲线、决策曲线）、可解释性汇总（DANNV2-beta 特征权值表与分段权值表、随机森林与 TabICL 的 SHAP 矩阵、三模型每证素前 5 症状）、大模型调用统计、方法与实验设置，以及核对报告 |
| [`predictions/`](../predictions/) | 外部测试集预测概率：12 个学习器 × 5 个种子 × 308 例 × 11 个证素，只有病例序号、概率和判定 |
| [`models/`](../models/) | 最终模型的说明、清单（含 SHA-256 与核对结论）、调用示例、导出核对脚本，以及换显卡重训的对比表与脚本；模型文件在 GitHub Release |
| [`dannv2_beta/`](../dannv2_beta/) | DANNV2-beta 源码与校验值（[`SOURCE.md`](../dannv2_beta/SOURCE.md)） |
| [`bishan_tizhong/`](../bishan_tizhong/) | 实验运行目录（`bishan_tizhong` 是实验名），去掉了病案数据。包括：实验定义 `bishan_tizhong_experiment.py`（全部设定都写在里面）；锁文件；学习器构成与参数；汇总 `results/summary/`（`main/` 主口径、`archive/` 全部口径）；360 个分片（12 学习器 × 5 种子 × 5 个外层折加全量训练）的逐折指标、阈值、校准、决策曲线、最终参数、模型清单、Optuna 调参记录与环境锁；部署开销 `results/cost/`；大模型调用流水 `llm_audit/`；可解释性汇总 `explain/` 与补实验脚本；数据字典 `data/` |
| [`scripts/`](../scripts/) | `build_paper_tables_v4.py`：由汇总排出 `results/` 并做核对 |
| [`environment/`](../environment/) | 运行环境：硬件、依赖版本（`pip freeze`）、三个预训练基础模型的权重文件名与 SHA-256 |
| [`docs/`](.) | 本说明、研究设计与结果、结果与模型的许可（[`LICENSE-results.md`](LICENSE-results.md)），以及 `SHA256SUMS`：仓库内全部文件的 SHA-256 |

## 最终模型

公开了 5 个学习器 × 5 个种子共 25 个最终模型，放在 [GitHub Release v1.0](https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/tag/v1.0) 附件里。它们由实验时保存的原模型文件导出，只去掉了对实验框架的依赖；在训练用的服务器上，对外部测试集的预测与论文存档逐位一致。文件名、SHA-256 与核对结论见 [`models/模型清单.csv`](../models/模型清单.csv)，导出与核对的经过和用法见 [`models/README.md`](../models/README.md)。

| 学习器 | 最终模型 | 原因 |
|---|---|---|
| Decision Tree、Random Forest、Extra Trees、DANNV2-beta、RealMLP | 已公开 | — |
| KNN | 不公开 | K 近邻没有可学习的权重，模型文件里存的就是全部训练病案，公开它等于公开病案数据 |
| TabPFN v3 | 不公开 | 预训练基础模型靠上下文学习，拟合时把全部训练病案存进模型，预测时连同待测病例一起送入预训练网络，模型文件里同样存着全部训练病案 |
| TabICL、TabDPT | 没有模型文件 | 同为上下文学习，模型就是“预训练权重 + 全部训练病案”；实验定义设定不保存，保存了也会因含训练病案而不公开 |
| DeepSeek-V4-Pro、GLM-5.3、Qwen3.8-Max | 没有模型文件 | 经厂商接口零样本调用，没有训练或保存模型 |

没有公开模型的学习器，外部测试集预测概率照样完整公开在 `predictions/`。

## 不需要数据就能做的

- **查看与引用全部结果**：`results/`、`predictions/`。
- **由汇总重新排出论文表格**（只需 numpy、pandas，不需要数据和实验框架）：

  ```
  python scripts/build_paper_tables_v4.py --summary bishan_tizhong/results/summary --out <输出目录> \
      --label-term 证素 --explain bishan_tizhong/explain --reference dannv2_beta
  ```

  输出的 `主结果/` 与本仓库的 `results/` 逐文件内容相同（换行符随操作系统而异）。`大模型调用统计.csv` 要读大模型的原始回答缓存，缓存含病例文字，不随包，所以这一个文件不会生成。
- **用最终模型预测新病例**：见 [`models/README.md`](../models/README.md)。
- **审计实验过程**：每个分片的逐折结果、每次调参试验的参数与得分、每个最终模型的构造参数与运行种子，都在 `bishan_tizhong/results/shards/`。

## 申请到数据后能做的

- 用公开的最终模型对外部测试集重新预测，与 `predictions/` 比对，并复算全部指标、区间与检验。在训练用的服务器上 25 个模型全部逐位一致；换到其他设备，树模型仍逐位一致，DANNV2-beta 与 RealMLP 有不超过 10⁻⁶ 的浮点差异，判定不变（见 [`models/模型清单.csv`](../models/模型清单.csv)）。
- 用 `dannv2_beta/` 源码重训 DANNV2-beta。换一张显卡重训与论文会差多少，见下文“复现预期”。
- 完整重跑整个实验（嵌套交叉验证、调参、阈值选择、bootstrap 检验），需要课题组自研的中医智能诊断实验框架 TCMHUBD。框架源码暂未随本仓库公开，需要时请与通讯作者联系。分片里被剔除的预测文件，其 SHA-256 仍记在 `*.npz.meta.json` 与 `bishan_tizhong/results/export/file_index.csv` 里，重跑后可以逐文件比对。

## 复现预期

| 做法 | 与论文的一致程度 |
|---|---|
| 用 `predictions/` 的预测概率复算指标（真值需申请病案数据） | 一致 |
| 用公开的最终模型重新预测 | 在训练用的服务器上逐位一致；换设备后树模型仍逐位一致，DANNV2-beta、RealMLP 的概率差不超过 10⁻⁶，判定不变 |
| 在 CPU 上按记录重训 Decision Tree、Random Forest、Extra Trees | Windows 上实测：15 个模型中 14 个逐位一致，Random Forest 种子 1 的概率最大差 4 × 10⁻⁵，判定不变 |
| 换一张显卡按记录重训 DANNV2-beta、RealMLP | 不能逐位一致，指标有小幅出入，见下表 |

GPU 训练的结果与软硬件环境有关。在训练用的环境（NVIDIA A100 80GB，torch 2.6.0+cu124）里按记录重训，结果逐位一致；换了显卡或 torch 版本，训练中的浮点舍入差异会逐步累积，得到的是另一个模型。我们在另一张显卡（RTX 5090 D，torch 2.11.0，Windows）上，用实验框架按记录的参数与种子，把两个模型的 5 个种子各重训一次，再用论文的部署阈值在外部测试集上比较：

| 学习器 | 指标 | 论文（5 种子均值 ± 标准差） | 换显卡重训（5 种子均值） | 平均差 | 平均差 ÷ 种子标准差 |
|---|---|---|---|---|---|
| DANNV2-beta | Macro-F1 | 0.784 ± 0.006 | 0.783 | −0.001 | 0.13 |
| DANNV2-beta | Brier 分数 | 0.0825 ± 0.0009 | 0.0831 | +0.0006 | 0.65 |
| DANNV2-beta | Macro-AUROC | 0.9365 ± 0.0012 | 0.9363 | −0.0003 | 0.24 |
| RealMLP | Macro-F1 | 0.766 ± 0.012 | 0.763 | −0.004 | 0.31 |
| RealMLP | Brier 分数 | 0.0936 ± 0.0027 | 0.0957 | +0.0021 | 0.79 |
| RealMLP | Macro-AUROC | 0.919 ± 0.006 | 0.910 | −0.009 | 1.51 |

- **DANNV2-beta**：15 项指标的平均差都不超过种子间标准差的 0.65 倍。逐例判定约有 1%–2% 翻转（每个种子 3388 个判定中 34–64 个），正负相抵，指标几乎不变。
- **RealMLP**：对数值误差更敏感，约 8% 的判定翻转（每个种子 262–299 个）。单个种子的 Macro-F1 最多差 0.020；Macro-AUROC 平均低 0.009，为种子间标准差的 1.5 倍，是 15 项指标中偏差最大的一项。
- 两个模型 15 项指标的 5 种子均值，都落在论文的合并种子 95% 区间内。
- 自己换环境重训时，可以按这个幅度判断：与论文的差别在种子间波动和 95% 区间之内，属于正常；明显超出时，先核对数据的 SHA-256、依赖版本、随机种子与输入精度（RealMLP 的输入为 float32）。

全部 15 项指标见 [`models/换显卡重训_指标汇总.csv`](../models/换显卡重训_指标汇总.csv)，逐种子的指标、概率差与判定翻转数见 [`models/换显卡重训_逐种子.csv`](../models/换显卡重训_逐种子.csv)。计算脚本是 [`models/compare_rebuild_metrics.py`](../models/compare_rebuild_metrics.py)，要读含特征与真值的存档预测，仅供查阅。脚本先用论文存档的预测复算：150 个指标值与论文逐种子长表的最大差为 10⁻¹⁶，口径一致。KNN 与三个预训练基础模型没有做重训对比。

## 不包含的内容

| 内容 | 原因 |
|---|---|
| 病案数据 `data.json` | 可向通讯作者申请；这里只放数据字典与 SHA-256 |
| 分片的预测文件 `predictions/*.npz`（360 个） | 含特征矩阵与真值。外部测试集的预测概率另以 `predictions/` 公开 |
| 大模型的原始回答缓存 | 请求全文就是病例文字 |
| 逐例导出表、分片里的病例抽样表 `case_study.csv`、逐例归因数组（特征权值、SHAP 值）、典型案例 | 含病例真值或特征，或可由归因反推病例症状。按特征汇总的归因表照常公开 |
| KNN、TabPFN v3 的最终模型；TabICL、TabDPT 与三家大模型没有模型文件 | 见上文“最终模型” |
| 实验框架 TCMHUBD 源码 | 暂未公开 |
| 预训练权重（TabPFN v3、TabICL、TabDPT） | 请从发布方获取，文件名与 SHA-256 见 `environment/` |
