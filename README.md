# Assessing the reliability of two-stage screening for brain stimulation protocols in a stochastic whole-brain model

So-Hyeon Yoo and Hyang-Sook Hoe

This repository accompanies a study of two-stage screening in a synthetic 76-node Wilson–Cowan network. It separates three questions. Does a fast search retain the candidates ranked highest at a finer integration step on the same paths? How do the selected candidates perform under independent noise? How much computation does selection require?

The manuscript contains Tables 1–7, Figs 1–5, and an S1 Appendix with Sections S1–S6, Tables S1–S12 and Figs S1–S5. The accompanying S2 File reports all regression terms for Table S10. The clinical analysis concerns an EEG-derived score. It does not test stimulation in patients.

## Getting started

Use a fresh checkout of the commit cited in the paper. The historical tag v1.0.0 predates the portable simulation and EEG analysis entry points. Its saved numerical results remain the reference for the checks below.

Run the commands from the repository root in an activated Python 3.12 environment. The analyses write to `results/` when invoked as shown. The first simulation may take longer while Numba compiles the kernel.

```sh
python -m pip install -r requirements.txt
python -m pip check
```

### Reproduce selection and cost results from saved scores

```sh
python code/analysis/analyze_saved_benchmark.py --out results/D7
python code/analysis/verify_saved_analyses.py --results results/D7
```

The first command reconstructs shortlist coverage, the six two-path selections, the comparison with Fast3, and the rescoring of alternative selections. The second performs nine numerical checks, including all 168 original policy choices. Decision costs use the recorded worker times. A new run on another computer need not have the same runtime.

To evaluate another model with the same data layout, pass `--scores`, `--jobs`, `--costs` and `--out` to the first script. Use the column names and path conventions in D7's `per_task_scores.csv`, `production_job_times.csv` and `spectral_decision_costs.csv`.

### Refit the EEG models and check saved predictions

```sh
python code/analysis/analyze_multicenter.py
python code/analysis/analyze_AD.py
python code/analysis/check_score_interpretability.py
python code/analysis/verify_tables.py
```

The first two scripts refit pooled and subgroup models using the public D4 feature table. They write to `results/multicenter/` and `results/AD/`. The third independently checks branch counts and compares the archived predictions. The last command requires both the D7 and EEG steps above. It compares 12 D4 and 9 D7 tables with the reference files, allowing absolute differences of 1e-9 and relative differences of 1e-10.

The public release contains 764 marker records. Of these, 753 linked to a demographic record, 751 also agreed on diagnosis and 654 met the complete-case criteria. The pooled models used 201 AD and 147 MCI participants. The 739 participants described in the source preprint describe that study’s cohort. We used the released marker records as the starting denominator.

To reproduce the coefficient file from the manuscript's S2 File, extract that archive and run its script with the two directory arguments shown below. It checks all 13 models against D4.

```sh
python path/to/reproduce_S10.py data/D4_clinical_transfer results/S10
```

### Replay the simulation for a selected path

```sh
python code/simulation/replay_extension.py
python code/simulation/replay_extension.py --person MCI:4 --rep 4 --dt 0.25 --input C12
```

Each command checks the 15 inputs and the eight sets of structural diagnostics, simulates a 240-second active condition and its matched sham, and compares the scores with D7 at an absolute tolerance of 1e-8. The default uses HC:0, path 0, 0.50 ms and C03. Specify `--input all` to simulate all 14 active inputs and one sham for the chosen case and path. Use codes from the S60 column of Table S2.

Paths 0–3 form the selection bank and paths 4–11 the evaluation bank. The 0.50-ms grid applies only to selection. The 0.125-ms grid covers eight prespecified cases on paths 0, 1, 4 and 5. The 0.25-ms grid covers both banks. All 6,240 case, path, grid and input combinations are listed in the spectral rows of D7. The two examples check selected paths only.

### Regenerate figures

```sh
python code/figures/plot_main_figures.py --out results/main_figures
python code/figures/plot_supp_figures_s3_s4.py --out results/supp_figures
```

These scripts generate Figs 1–5 and S3–S4 from saved outputs. The other supplementary figures are provided as archived artwork.

## Where to find the evidence

| Files | Contents | Manuscript locations |
| --- | --- | --- |
| [D1](data/D1_model_and_cohorts) | Connectivity, projection, synthetic templates, schedules, channel order and 76-node inputs for the 60-second extension | Fig 1, Tables S1–S2 |
| [D2](data/D2_initial_benchmark) | Initial confirmation results, including Top3 and other comparisons in the original summary and individual tables | Table 3, Table S3, Figs S1–S2 |
| [D3](data/D3_structural_sensitivity) | Permutation, matrix diagnostics, paired results and targeted finer-grid follow-up | Table 6, Fig 5, Table S8 |
| [D4](data/D4_clinical_transfer) | Multicenter EEG features, adjusted associations, predictions and branch counts | Table 7, Tables S9–S11, Fig S5, S2 File |
| [D5](data/D5_composite_objectives) | Exploratory composite objectives and gamma-term sensitivity | Section S2 |
| [D6](data/D6_auxiliary_and_signals) | Eight example recordings and targeted 125-µs comparisons | Fig 1, Table S7, Fig S4 |
| [D7](data/D7_benchmark_evaluation) | Extension scores, run times, policy choices, bootstrap summaries and measurement sensitivity | Tables 1–5, Figs 2–4, Tables S4–S6, Fig S3 |

The EEG sources for the previously examined cohorts in Table S12 are listed in [the source notices](THIRD_PARTY_NOTICES.md). D4 covers the multicenter analysis. The original benchmark signal archive, native head meshes, raw clinical EEG and historical production job directories are outside this repository. The original production scripts `analyze_extension.py`, `summarize_extension.py`, `analyze_structural.py` and `analyze_targeted_125us.py` document how those job outputs were processed. They require the original run directories. Use the commands above for this checkout.

## Data provenance and reuse

[DATA_INDEX.csv](data/DATA_INDEX.csv) lists data files and hashes. [SHA256SUMS.txt](SHA256SUMS.txt) covers the repository files except the checksum list itself. Use unmodified files with their original line endings for checksum verification.

Original code and synthetic outputs are under the [MIT License](LICENSE). Third-party inputs and derived assets retain their source terms. The regional electric-field vectors are derived from simulations on Ernie Extended v1.0 and are subject to CC BY-NC 4.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution, source links and reuse terms.
