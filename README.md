<div align="center">

# TCM-Obesity-Syndrome-DANNV2

**Interpretable Intelligent Syndrome Differentiation for Obesity<br>in Low-computing-power Scenarios Based on a Distribution-aware Algorithm**

English · [简体中文](README.zh-CN.md)

[![License: MIT | CC BY 4.0](https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY%204.0-blue.svg)](docs/LICENSE-results.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](environment/environment.txt)
![Paper under review](https://img.shields.io/badge/paper-under%20review-lightgrey.svg)

</div>

This is the reproducibility package of the paper above. It compares **DANNV2-beta**, a distribution-aware
neural network, with 11 models for multi-label syndrome-element differentiation of obesity in traditional
Chinese medicine (TCM). Pretrained tabular foundation models such as TabPFN perform well but demand large
GPU memory, classical machine learning models are cheap but less accurate, and general-domain LLMs carry a
risk of privacy leakage. The study explores trustworthy and interpretable syndrome differentiation under
low computing power, approaching the predictive performance of foundation models while lowering deployment
requirements.

The repository holds the experiment definition, all results, predicted probabilities on the external test
set, interpretability outputs and the DANNV2-beta source code. Twenty-five final models are attached to
[Release v1.0](https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/tag/v1.0).
**It contains no case-level data.**

```mermaid
flowchart LR
    A["1586 TCM case records<br>of obesity"] --> B["Split by publication year<br>train 1278 · external test 308"]
    B --> C["12 learners<br>nested CV 5 × 3 · 5 seeds"]
    C --> D["Evaluation<br>performance · calibration · utility<br>cost · interpretability"]
```

## Key results

On the temporal external test set (308 cases, 11 syndrome elements):

- TabICL and TabPFN v3 achieved the highest Macro-F1 of 0.802 and 0.796. DANNV2-beta ranked third with
  0.784, with no statistically significant difference from either of them.
- The Brier score of DANNV2-beta was 0.082, not significantly different from that of TabICL and 36% to 47%
  lower than those of the classical machine learning models. The 3 LLMs showed high recall but low precision.
- Within the threshold probability range of 0.10 to 0.85, the mean net benefit of DANNV2-beta across the
  11 syndrome elements was 0.218, second only to TabICL (0.222).
- Batch inference of DANNV2-beta took 0.11 ms per case, 99.9% lower than TabICL and TabPFN v3, and its
  peak GPU memory during training was 356 MB, 97% and 94% lower than theirs. Its predictive basis was
  largely consistent with TCM syndrome differentiation theory.

All 12 learners with seed standard deviations, bootstrap 95% intervals and Holm-corrected pairwise tests:
[Table 2](results/%E8%A1%A82_%E6%80%BB%E4%BD%93%E6%80%A7%E8%83%BD_%E5%A4%96%E9%83%A8%E6%B5%8B%E8%AF%95%E9%9B%86.md)
and [study details](docs/study.md) (both in Chinese).

## Quick start

**Check the package and rebuild the paper tables** (numpy and pandas only, no case data, a few seconds):

```bash
git clone https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2.git
cd TCM-Obesity-Syndrome-DANNV2
sha256sum -c --quiet docs/SHA256SUMS      # no output = every file is intact

pip install numpy pandas
python scripts/build_paper_tables_v4.py --summary bishan_tizhong/results/summary --out rebuilt \
    --label-term 证素 --explain bishan_tizhong/explain --reference dannv2_beta
```

The run ends with `全部一致` (all checks pass), and `rebuilt/主结果/` matches `results/` file by file.

**Predict with a released final model** (needs scikit-learn 1.8.0, the version the models were saved with):

```bash
curl -LO https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/download/v1.0/decision_tree_seed0.joblib
python models/predict_example.py --model decision_tree_seed0.joblib --cases cases.csv --out pred.csv
```

`cases.csv` has one row per case, with columns named after the 348 features in the
[data dictionary](bishan_tizhong/data/%E6%95%B0%E6%8D%AE%E5%AD%97%E5%85%B8.csv). The output gives the
probability of each of the 11 syndrome elements and the decision at the paper's deployment threshold.
DANNV2-beta and RealMLP need torch as well. See [models/README.md](models/README.md) (Chinese).

## Reproducing the paper

| Level | What you can do | Needs | Guide |
|---|---|---|---|
| Inspect | Read every table, prediction, per-fold log and Optuna trial | Nothing | [Without data](docs/reproduce.md#%E4%B8%8D%E9%9C%80%E8%A6%81%E6%95%B0%E6%8D%AE%E5%B0%B1%E8%83%BD%E5%81%9A%E7%9A%84) |
| Rebuild | Regenerate the paper tables and rerun the consistency checks | numpy, pandas | [Quick start](#quick-start) |
| Re-predict | Score the external test set with the final models and recompute all metrics | Case data | [models/README.md](models/README.md) |
| Retrain | Retrain DANNV2-beta, or rerun the whole experiment | Case data, GPU, TCMHUBD framework | [With data](docs/reproduce.md#%E7%94%B3%E8%AF%B7%E5%88%B0%E6%95%B0%E6%8D%AE%E5%90%8E%E8%83%BD%E5%81%9A%E7%9A%84) |

The guides under `docs/` and `models/` are in Chinese.

Case data and the TCMHUBD experiment framework are available from the corresponding author on request.
Re-predicting with the released models is bit-identical on the training server. On other devices the tree
models stay bit-identical and DANNV2-beta and RealMLP differ by less than 10⁻⁶, with no decision changed.
Retraining on another GPU gives a slightly different model, and the
[expected deviations](docs/reproduce.md#%E5%A4%8D%E7%8E%B0%E9%A2%84%E6%9C%9F) are measured.

Final models of Decision Tree, Random Forest, Extra Trees, DANNV2-beta and RealMLP are released for all 5
seeds. KNN and TabPFN v3 are withheld because their model files store every training case, and TabICL,
TabDPT and the three LLMs have no model files. Predicted probabilities of all 12 learners are in
`predictions/`. Details are in [docs/reproduce.md](docs/reproduce.md) (Chinese).

## Repository layout

```
results/          Paper tables 0–5, long tables, pairwise tests, cost, thresholds, plot data, interpretability
predictions/      External test set probabilities: 12 learners × 5 seeds × 308 cases × 11 elements
models/           Final-model manifest with SHA-256, usage example, export and GPU-rebuild comparison
dannv2_beta/      DANNV2-beta source code and checksums
bishan_tizhong/   Experiment run without case data: definition, locks, 360 shards, Optuna logs, cost, LLM audit
scripts/          build_paper_tables_v4.py, which rebuilds results/ from the summaries and checks them
environment/      Hardware, pip freeze, SHA-256 of the pretrained weights
docs/             Study details and reproduction guide (Chinese), results license, SHA256SUMS
```

## Citation

The paper is under review. Until it is published, please cite this repository:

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

## License

Code (`dannv2_beta/`, `scripts/`, `models/predict_example.py` and the `.py` files under `bishan_tizhong/`) is released
under the MIT License, see [LICENSE](LICENSE). Results and models (`results/`, `predictions/`, the result
files under `bishan_tizhong/` and the model files in the Release) are released under CC BY 4.0, see
[docs/LICENSE-results.md](docs/LICENSE-results.md). Third-party software and pretrained weights (TabPFN v3,
TabICL, TabDPT, pytabkit) are not redistributed and keep their own licenses.
