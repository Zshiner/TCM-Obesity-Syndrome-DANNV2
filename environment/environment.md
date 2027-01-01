# 运行环境

| 项目 | 版本 |
|---|---|
| 操作系统 | Ubuntu 22.04 |
| 处理器 | Intel Xeon Gold 6430，32 核 |
| 显卡 | NVIDIA A100 80 GB |
| Python | 3.12.13 |
| torch | 2.6.0 |
| scikit-learn | 1.8.0 |
| optuna | 4.8.0 |
| tabpfn、tabicl、tabdpt、pytabkit | 8.0.8、2.1.1、1.2.0、1.7.3 |
| shap | 0.51.0 |

- [`pip_freeze.txt`](pip_freeze.txt)：上述服务器的完整依赖。
- [`pip_freeze_shap_random_forest.txt`](pip_freeze_shap_random_forest.txt)：随机森林的 SHAP 值在另一台 Windows 计算机上计算，这是那台计算机的依赖。其余结果都在上述服务器上得到。
- [`pretrained_weights_sha256.tsv`](pretrained_weights_sha256.tsv)：TabPFN v3、TabICL、TabDPT 预训练权重的文件名与 SHA-256。权重请从各自发布方获取。

两份依赖清单都去掉了实验框架 TCMHUBD 一行，该框架不在本仓库。
