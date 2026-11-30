# Numerical and Structural Sensitivity of Candidate Selection in a Whole-Brain Stimulation Model

Public data and code repository accompanying the *Human Brain Mapping* Technical Report:

> **Numerical and structural sensitivity of candidate selection in a whole-brain stimulation model**  
> So-Hyeon Yoo, Hyang-Sook Hoe*

## Overview

This repository provides the simulation code, saved numerical outputs, statistical verification scripts, and figure-generation code supporting all main tables (Tables 1–7), main figures (Figures 1–5), and supplementary tables/figures (Tables S1–S15; Figures S1–S5).

The benchmark evaluates a two-stage coarse-to-fine candidate-selection procedure (0.50-ms screening with 0.25-ms Top2 shortlist refinement) in a synthetic 76-node Wilson–Cowan whole-brain stimulation model, separating three evaluation outputs:

1. **Shortlist coverage** relative to matched-path exhaustive 0.25-ms evaluation (`Ref2`)
2. **Independent-noise performance** (held-out spectral proximity Δ*H* and stratified paired bootstrap intervals across 8 independent evaluation paths)
3. **Selection decision cost** (recorded worker-minutes, including a post hoc similar-cost `Fast3` baseline)

Sensitivity analyses cover all six overlapping two-path selection combinations, common 50-s spectral measurement definitions (including common-objective rescoring), an equal-mixture connectivity stress (*M*<sub>alt</sub>), targeted 125-µs grid checks, and an exploratory resting-EEG reference-transfer diagnostic.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── CITATION.cff
├── requirements.txt
├── SHA256SUMS.txt
├── code/
│   ├── simulation/                 # 76-node Wilson-Cowan kernel, Brownian path builder, worker
│   ├── analysis/                   # Saved-score benchmark evaluation, independent verifier, sensitivity scripts
│   └── figures/                    # Scripts to reproduce Main Figures 1-5 and Supplementary Figures S3-S4
├── data/
│   ├── DATA_INDEX.csv              # File-level map of reproducibility datasets D1-D7
│   ├── D1_model_and_cohorts/       # Synthetic 76-node connectivity, coordinates, templates, specification
│   ├── D2_initial_benchmark/       # Initial 6-case confirmation coverage, losses, and sensitivities
│   ├── D3_structural_sensitivity/  # Permutation, matrix diagnostics, 8-case contrasts, MCI:1 125-us check
│   ├── D4_clinical_transfer/       # Derived resting-EEG clinical transfer summaries and predictions
│   ├── D5_composite_objectives/    # Composite objective definitions and gamma-term ablations
│   ├── D6_auxiliary_and_signals/   # Baseline PSD data, targeted 125-us paths, 8 signal exemplars (.npz)
│   └── D7_benchmark_evaluation/         # Extension saved-score tables and reconstructed benchmark evaluation outputs
└── figures/
    ├── main/                       # Publication Figures 1-5 (PDF, SVG, 600-DPI PNG/TIFF)
    └── supplementary/              # Supplementary Figures S1-S5 (PDF, SVG, 600-DPI PNG/TIFF)
```

## Quick Reproduction

Tested with Python 3.12 (`numpy`, `scipy`, `pandas`, `scikit-learn`, `statsmodels`, `matplotlib`, `Pillow`).

```bash
pip install -r requirements.txt

# 1. Recompute all D7 saved-score benchmark analyses (coverage, path pairs, Fast3, cross-evaluation)
python code/analysis/analyze_saved_benchmark.py

# 2. Run independent numerical reconstruction checks (9/9 assertions)
python code/analysis/verify_saved_analyses.py

# 3. Regenerate Main Figures 1-5 and Supplementary Figures S3-S4 (600 DPI PNG/TIFF + PDF/SVG)
python code/figures/plot_main_figures.py --out figures/main
python code/figures/plot_supp_figures_s3_s4.py --out figures/supplementary
```

### Applying the Saved-Score Evaluation to External Models

`code/analysis/analyze_saved_benchmark.py` also accepts external CSV tables conforming to the format documented in Supplementary Section S3 and `data/D7_benchmark_evaluation/`:

```bash
python code/analysis/analyze_saved_benchmark.py \
    --scores path/to/per_task_scores.csv \
    --jobs path/to/production_job_times.csv \
    --costs path/to/spectral_decision_costs.csv \
    --out path/to/output_dir
```

## External Data Sources & Licensing

- **Original code and synthetic outputs**: Released under the MIT License (see `LICENSE`).
- **Third-party assets and external datasets**: Native head meshes and full raw electric-field collections are not redistributed here. Derived regional electric-field weights originate from the Ernie Extended v1.0 template (Van Hoornweder et al., 2024; CC BY-NC 4.0). Clinical transfer summaries are derived from publicly released resting-EEG markers (Zenodo DOI `10.5281/zenodo.20206227`, CC BY 4.0) and additional public cohorts (OpenNeuro `ds004504`, Figshare `5450293`, Leipzig LEMON `10.1038/sdata.2018.308`). See `THIRD_PARTY_NOTICES.md` for complete attribution and reuse terms.
