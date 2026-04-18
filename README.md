# EyeRobo Myopia Referral Triage

Reframing non-cycloplegic pediatric myopia screening as a binary referral-triage classification task, and validating a portable handheld photorefractor against cycloplegic gold standard on 1,129 eyes from 574 school-aged children. A single-threshold rule on the non-cycloplegic spherical equivalent achieves sensitivity 0.946, specificity 0.894, and area under the ROC curve 0.964 (95% bootstrap CI 0.939 to 0.982) at the any-myopia threshold of −0.50 D, and is non-inferior to a benchtop auto-refractor under a pre-specified 0.05 AUC margin.

**Paper:** _Non-Cycloplegic Myopia Screening in Chinese School Children: Clinical Validation of the EyeRobo Vision Screener_

**Dataset:** the same cohort used in the parent regression study, publicly released at [Usama1002/cycloplegic-refraction-prediction](https://github.com/Usama1002/cycloplegic-refraction-prediction). This repo does not redistribute the dataset; point `EYEROBO_DATA` at the CSV from that repo.

## Overview

![ROC curves at three referral thresholds](assets/fig1_roc.png)

The clinical question addressed here is binary: should a child with a non-cycloplegic measurement be referred for a full cycloplegic examination? Prior work has treated the gap between non-cycloplegic and cycloplegic refraction as a regression problem and reported mean absolute errors in the 0.2 to 0.6 D range. That is the wrong framing for school-screening triage. We evaluate the same measurements as a diagnostic classifier at three clinically meaningful thresholds (any myopia SE ≤ −0.50 D, moderate myopia ≤ −3.00 D, high myopia ≤ −6.00 D) using 5-fold GroupKFold cross-validation on patient identifier, a Youden-optimal cutoff selected per training fold, and 2,000-resample paired bootstrap confidence intervals. The head-to-head comparison against an AR-1 Nidek benchtop auto-refractor is paired at the eye level and evaluated under a pre-specified non-inferiority margin of 0.05 in AUC.

## Requirements

- Python 3.10 or newer
- NumPy, pandas, SciPy, scikit-learn, matplotlib
- [TabPFN v2](https://github.com/PriorLabs/TabPFN) for the tabular foundation-model augmentation (optional; the code falls back to logistic regression if TabPFN is not installed)

```bash
pip install -r requirements.txt
```

A GPU is not required. The full pipeline runs in under two minutes on four CPU cores.

## Dataset Setup

Download the anonymized CSV from the parent repository:

```bash
git clone https://github.com/Usama1002/cycloplegic-refraction-prediction.git
export EYEROBO_DATA=$(pwd)/cycloplegic-refraction-prediction/data/dataset.csv
```

or place the CSV at `data/dataset.csv` in this repository root (default path).

The dataset contains 1,129 eyes from 574 children aged 6 to 18, with same-day measurements from the EyeRobo Vision Screener, an AR-1 Nidek auto-refractor, an IOL Master biometer, and cycloplegic refraction with 1% cyclopentolate as the reference standard.

## Repository Structure

```
eyerobo-myopia-triage/
├── experiments/
│   ├── prepare.py                 # Evaluation harness (CV, metrics, bootstrap, DCA)
│   ├── experiment.py              # Main pipeline (all scenarios, subgroups, head-to-head)
│   ├── experiment_plan.yaml       # Pre-specified design, thresholds, feature sets
│   ├── analysis_report.md         # Narrative interpretation of the results
│   ├── comprehensive_results.json # Authoritative per-scenario metrics and CIs
│   └── results.tsv                # Iteration log
├── scripts/
│   └── generate_figures.py        # Reproduces all four publication figures
├── assets/                        # Pre-rendered figures (PNG + PDF)
├── requirements.txt
├── LICENSE
└── README.md
```

## Running the Experiment

From the repository root:

```bash
# 1. Run the full classification pipeline
python3 experiments/experiment.py

# 2. Regenerate the four publication figures
python3 scripts/generate_figures.py
```

`experiment.py` writes `experiments/comprehensive_results.json` containing every scenario (EyeRobo threshold, AR-1 threshold, TabPFN with and without IOL Master biometry), all three thresholds, per-seed aggregated metrics, 95% paired bootstrap CIs, age / severity / astigmatism / gender subgroups, per-eye and per-patient aggregation, and decision-curve net-benefit points.

`generate_figures.py` consumes that JSON plus the raw OOF predictions it regenerates on the fly, and writes the four figures into `assets/`.

## Key Results

Primary endpoint at the any-myopia threshold (SE ≤ −0.50 D), mean across three seeds with 95% paired bootstrap CIs:

| Configuration | AUC (95% CI) | Sensitivity | Specificity | Youden J |
|---|---|---|---|---|
| EyeRobo threshold rule | 0.964 (0.939 – 0.982) | 0.946 | 0.894 | 0.840 |
| AR-1 threshold rule | 0.969 (0.948 – 0.986) | 0.960 | 0.886 | 0.847 |
| EyeRobo + TabPFN + IOL biometry | 0.979 (0.966 – 0.986) | 0.944 | 0.873 | 0.817 |

Paired bootstrap head-to-head: AUC difference (AR-1 − EyeRobo) = 0.005, 95% CI [−0.022, +0.034]. Under the pre-specified non-inferiority margin of δ = 0.05, the portable device is formally non-inferior to the benchtop device on the classification endpoint.

Age-stratified EyeRobo performance at the any-myopia threshold:

| Age band | n | AUC | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| 6–9 years | 340 | 0.930 | 0.930 | 0.868 |
| 10–14 years | 606 | 0.982 | 0.954 | 0.944 |
| 15–18 years | 126 | 0.983 | 0.949 | 1.000 |

The deployment rule is a simple scalar cutoff: refer a child whose non-cycloplegic EyeRobo spherical equivalent is more myopic than approximately −1.12 D for a full cycloplegic examination.

## License

MIT License. See [LICENSE](LICENSE) for details.
