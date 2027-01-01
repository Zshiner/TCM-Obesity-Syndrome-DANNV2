# DANNV2-beta 源码

论文使用的分布感知网络 DANNV2-beta。论文按固定配置使用，不做超参数搜索，一个网络同时输出 11 个证素的概率。

| 文件 | 作用 | SHA-256 |
|---|---|---|
| `dannv2_beta_ml.py` | 多标签版，论文实际使用的模型 `DANNV2BetaMLClassifier` | `ba52edf595e8bb19612937d8f5c99595f292b8f89cd99a4369de7d7663ff1ce2` |
| `dannv2_beta.py` | 单标签版，提供多标签版复用的常量与组件，导入时核对校验值 | `ce8c912de29e05f8a611ab0b78c2a1e5e70af0a7d40ad8d9dee54953cbf66fc8` |
| `dannv2_weights.py` | 由训练好的模型计算特征权值，论文图 7 的 DANNV2-beta 部分由它得到 | `cf92bc4eb181a126a5b56d87dce876fdbaf35f5b8fd0184935c958e1ab351b43` |

三个文件与实验所用文件逐字节相同，注释也保持原样。

```python
import sys
sys.path.insert(0, "dannv2_beta")
from dannv2_beta_ml import DANNV2BetaMLClassifier

clf = DANNV2BetaMLClassifier(device="cpu", random_state=0)   # device 可为 "cpu"、"cuda"、"auto"
clf.fit(X_train, Y_train)                                    # X：N × 特征数，Y：N × 证素数的 0/1 矩阵
P = clf.predict_proba(X_test)                                # N × 证素数的概率
```

显卡训练的结果与显卡型号、torch 版本有关，换设备重新训练得到的模型不会与论文的逐位相同。
