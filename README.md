<div align="center">

# TCM-Obesity-Syndrome-DANNV2

**Interpretable Intelligent Syndrome Differentiation for Obesity<br>in Low-computing-power Scenarios Based on a Distribution-aware Algorithm**

English · [简体中文](README.zh-CN.md)

[![License: MIT | CC BY 4.0](https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY%204.0-blue.svg)](docs/LICENSE-results.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](environment/environment.md)
![Paper under review](https://img.shields.io/badge/paper-under%20review-lightgrey.svg)

</div>

This is the reproducibility package of the paper above. The paper compares the distribution-aware neural network **DANNV2-beta** with
11 models under one protocol for multi-label syndrome-element differentiation of obesity in traditional
Chinese medicine (TCM). Pretrained foundation models perform well but demand large GPU memory. Classical
machine learning models have low computational cost but insufficient differentiation performance.
General-domain LLMs still need to improve in syndrome differentiation and carry a risk of privacy leakage.
The study explores trustworthy and interpretable syndrome differentiation under low computing power,
approaching the predictive performance of foundation models while lowering deployment requirements.

**The case records are not released with the paper or this repository.** See the [data description](docs/data.md)
(Chinese).

```mermaid
flowchart LR
    A["1586 TCM case records<br>of obesity"] --> B["Split by publication year<br>train 1278 · external test 308"]
    B --> C["12 models<br>nested CV 5 × 3 · 5 random seeds"]
    C --> D["Evaluation<br>performance · calibration · utility<br>cost · interpretability"]
```

## Key results

On the temporal external test set (308 cases, 11 syndrome elements):

- DANNV2-beta achieved a Macro-F1 of 0.784, compared with 0.802 for TabICL and 0.796 for TabPFN v3, and
  neither difference was statistically significant after Holm correction.
- The Brier score of DANNV2-beta was 0.082, which did not differ significantly from that of TabICL and was
  36% to 47% lower than those of the classical machine learning models. The 3 LLMs showed high recall but
  low precision.
- Within the threshold probability range of 0.10 to 0.85, the net benefit of DANNV2-beta was higher than
  those of the treat-all and treat-none strategies for all 11 syndrome elements, with a mean of 0.218.
- Batch inference of DANNV2-beta took 0.11 ms per case, 99.9% lower than those of TabICL and TabPFN v3, and
  its peak GPU memory during training was 356 MB, 97% and 94% lower than theirs. Its predictive basis was
  largely consistent with TCM syndrome differentiation theory.

The full numbers for all 12 models are in [Tables 3 to 5 of the paper](results/paper_tables.md) (Chinese).

## Quick start

**Check the package and rebuild the paper tables** (numpy and pandas only, no case data):

```bash
git clone https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2.git
cd TCM-Obesity-Syndrome-DANNV2
sha256sum -c --quiet docs/SHA256SUMS      # no output = every file is intact

pip install numpy pandas
python scripts/build_paper_tables.py      # last line 全部一致 = all checks pass
```

The script rebuilds Tables 3, 4 and 5, recomputes the Holm correction from the raw P values, and checks the
derived numbers quoted in the text.

**Predict with a released final model** (needs scikit-learn 1.8.0, the version the models were saved with):

```bash
curl -LO https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/download/v1.0/decision_tree_seed0.joblib
python models/predict_example.py --model decision_tree_seed0.joblib --cases cases.csv --out pred.csv
```

`cases.csv` has one row per case, with columns named after the 348 features in the
[feature dictionary](experiment/feature_dictionary.csv). The output gives the probability of each of the 11
syndrome elements and the decision at the deployment threshold used in the paper. DANNV2-beta and RealMLP
also need torch. See [models/README.md](models/README.md) (Chinese).

## What is and is not included

| Included | Location |
|---|---|
| Experiment definition, search spaces, LLM prompt, final parameters, deployment thresholds | [`experiment/`](experiment/) |
| Numbers behind Tables 3 to 5 and Figures 3 to 7, pairwise tests | [`results/`](results/) |
| Predicted probabilities of all 12 models on the external test set | [`predictions/`](predictions/) |
| Final models of 5 learners, 5 random seeds each | [Release v1.0](https://github.com/Zshiner/TCM-Obesity-Syndrome-DANNV2/releases/tag/v1.0) |
| DANNV2-beta source code | [`dannv2_beta/`](dannv2_beta/) |

Not included:

- The case records. Per-case true labels of the external test set are not provided as a separate file either.
- The final models of KNN and the 3 pretrained foundation models, which contain the training cases.
- The TCMHUBD experiment framework.

[docs/contents.md](docs/contents.md) (Chinese) maps every table and figure to its file, lists all files and
defines how each number is computed.

## Repository layout

```
experiment/     Experiment definition, search spaces, LLM prompt, feature dictionary, final parameters, thresholds
results/        Numbers behind the tables and figures, and the pairwise tests
predictions/    External test set probabilities: 12 models × 5 seeds × 308 cases × 11 elements
models/         Final-model manifest with SHA-256 and a usage example
dannv2_beta/    DANNV2-beta source code and feature-weight code
environment/    Hardware, package versions, SHA-256 of the pretrained weights
scripts/        build_paper_tables.py, which rebuilds the tables and checks the numbers
docs/           Contents mapped to the paper and data description (Chinese), results license, SHA256SUMS
```

## Citation

The paper is under review. Until it is published, please cite this repository:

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

## License

Code is released under the MIT License, see [LICENSE](LICENSE). Results and models are released under
CC BY 4.0, see [docs/LICENSE-results.md](docs/LICENSE-results.md) for the scope. Third-party software and
pretrained weights (TabPFN v3, TabICL, TabDPT, pytabkit) are not redistributed and keep their own licenses.
