# PROJECT FILE INVENTORY

**Root:** `C:\Users\kagga\OneDrive\Documents\Desktop\ML`
**Last updated:** 2026-11-18 (Phase 8 added)

Legend: **FROZEN** = a research artifact that must not be modified ·
**NEW** = created during Phases 4–7 · **LEGACY** = pre-existing, superseded
but preserved.

---

## 1. Critical frozen artifacts

| File | Role | SHA-256 (first 16) | Status |
|---|---|---|---|
| `outputs\models_full45\fused_refined_0.5s_XGBoost.joblib` | **The frozen model (Candidate B)** | `18b722f0a4a877f6…` | FROZEN |
| `outputs\lobby2_test_predictions.csv` | Frozen per-row predictions, 55,042 rows | `ac1f001871f58abf…` | FROZEN |
| `outputs\final_frozen_config.json` | The frozen configuration record | `1cc657b11f56e39e…` | FROZEN |
| `historical_experiment_archive\phase2_feature_recovery\fused_refined_reconstructed.json` | Reconstructed 351 base feature names | `4db4e3009facd20d…` | FROZEN |
| `historical_experiment_archive\phase3_frozen_evaluation\run_frozen_evaluation_predictions.csv` | Phase 3 reproduced predictions | `7044820944041b25…` | FROZEN |
| `historical_experiment_archive\cached_data\lobby2_test_fused_refined_0.5s.parquet` | Lobby 2 cached evaluation set, 315 MB | `1b6bdb92924fd7ad…` | FROZEN |

All six were verified unchanged (SHA-256 before and after) by
`demo\test_demo.py` on 2026-11-18.

---

## 2. Top-level scripts

| File | Role | Status |
|---|---|---|
| `run_frozen_evaluation.py` | **Reproduces the frozen Lobby 2 evaluation end-to-end from cached features.** This is the authoritative evaluation script. | FROZEN (Phase 3) |
| `load_data.py` | Loading, cleaning, per-track imputation → `cleaned_data.parquet` | Active |
| `features.py` | Feature-group construction and leakage removal (`quickfix` / `fullfix`) | Active |
| `split.py` | Session-level split with zero-overlap assertion | Active |
| `windows.py` | Original mean-only window construction | LEGACY |
| `build_temporal.py`, `build_temporal_v2.py` | Temporal window construction (v2 produced the frozen 1,053 interface) | Active |
| `train.py`, `evaluate.py`, `run_all.py` | **Original 45-model grid pipeline — superseded.** These implement the earlier mean-only configuration, not the frozen one. Deliberately left untouched. | LEGACY |
| `make_final_plots.py`, `make_fig7_timeline.py` | Research plotting | Active |
| `build_submission.py` | Assembles `FINAL_SUBMISSION\` | NEW |
| `lobby1_only_pruning_sweep.py` | **Phase 8** — Lobby-1-only pruning-threshold sweep (250 fits) | NEW |
| `analyze_lobby1_pruning_sweep.py` | **Phase 8** — independent statistical analysis | NEW |
| `evaluate_lobby1_selected_candidate.py` | **Phase 8** — candidate Lobby 2 evaluation, **deliberately not run** | NEW |

---

## 3. `demo\` — demonstration application (NEW)

| File | Role |
|---|---|
| `app.py` | Six-tab Streamlit application |
| `config.py` | Paths, frozen constants, standing disclosures |
| `model_loader.py` | Model loading, feature-interface validation, positive-class resolution |
| `prediction.py` | Scoring, confusion cells, metric definitions (trapezoidal PR-AUC) |
| `visualization.py` | Plotly figures |
| `feature_semantics.py` | Naming-convention grouping of the 351 base features |
| `prepare_demo_data.py` | Builds the demo data bundle; refuses to write if metrics do not reproduce |
| `test_demo.py` | 58-check verification suite |
| `test_results.json` | Last verification run — 58/58 passed |
| `README.md` | Purpose, structure, install and run commands, troubleshooting, limitations |
| `requirements.txt` | Pinned demo dependencies |
| `.streamlit\config.toml` | Fixed light theme |
| `data\lobby2_demo_samples.parquet` | 1,200 real Lobby 2 samples × 1,053 features (7.3 MB) |
| `data\lobby2_demo_samples_meta.json` | Bundle provenance and verification figures |
| `data\lobby2_frozen_predictions.parquet` | All 55,042 frozen predictions (0.9 MB) |
| `assets\screenshots\01..06*.jpg` | Six real screenshots of the running application |
| `.venv-demo\` | Isolated environment — not part of the submission |

---

## 4. `FINAL_REPORT\` (NEW)

| File | Role |
|---|---|
| `FINAL_PROJECT_REPORT.md` | Editable source, 25 sections + appendix (incl. Section 21.2, Phase 8) |
| `FINAL_PROJECT_REPORT.docx` | Word document, 35 pages, 10,172 words |
| `FINAL_PROJECT_REPORT.pdf` | PDF export |
| `build_report_docx.py` | Markdown → Word converter |

## 5. `FINAL_PRESENTATION\` (NEW)

| File | Role |
|---|---|
| `FINAL_REVIEW_PRESENTATION.pptx` | 15 slides, 16:9, speaker notes throughout |
| `FINAL_REVIEW_PRESENTATION.pdf` | PDF export |
| `make_presentation.py` | Deck builder |
| `make_figures.py` | Chart generator (reads project result files) |
| `make_phase8_figures.py` | **Phase 8** chart generator |
| `figures\*.png` | Twelve generated charts (8 main + 4 Phase 8) |

## 6a. `outputs_lobby1_pruning_sweep\` (NEW, Phase 8 working outputs)

Raw sweep outputs and the preserved `stage_a_primary_seed\` copy. Mirrored
into `historical_experiment_archive\phase8_lobby1_only_pruning_sweep\`.

## 6. `FINAL_SUBMISSION\` (NEW)

`01_Final_Report\` · `02_Final_Presentation\` · `03_Demo_Application\` ·
`04_Source_Code\` · `05_Research_Results\` · `06_Documentation\` ·
`FINAL_README.md` · `FINAL_PROJECT_AUDIT.md` · `SUBMISSION_MANIFEST.json`

---

## 7. `historical_experiment_archive\` — read-only backup (Phase 1)

| Folder | Contents |
|---|---|
| `scripts\` | 17 scripts that produced the frozen configuration (threshold sweep, CV, ablations, latency, failure cases, verification) |
| `results\` | Threshold sweep, seed robustness, CV, temporal and full-45 results; raw `y_prob` / `y_true` arrays |
| `cached_data\` | Lobby 1 window cache (296 MB) and Lobby 2 test cache (315 MB) |
| `models\` | `mean_std_only_fused_0.5s_XGBoost.joblib` — unique ablation model |
| `phase2_feature_recovery\` | Reconstructed feature list, validator, raw validation log |
| `phase3_frozen_evaluation\` | Reproduced predictions and results JSON |
| `phase8_lobby1_only_pruning_sweep\` | **Phase 8** — scripts, raw 250-row per-fold table, per-seed results, paired statistics, execution logs, 4 figures, findings README. Kept separate from the frozen evaluation. |
| `README.md` | What the archive is and why it exists |

## 8. `outputs\` — research results

Frozen config, the 45-model grid and pivot, temporal and pruning ablations,
seed robustness, CV results, baselines, latency, retention, splits, feature
diagnostics, feature importance, failure cases, frozen predictions, plots,
and the `models*`/`archive_*` directories. `RESULTS.md` and
`feature_sets.json` describe the **superseded** mean-only pipeline — see
`PATH_A_PROJECT_STATUS_AUDIT.md` §2.

## 9. Presentations (pre-existing)

| File | Note |
|---|---|
| `First-Review-Output\PATH_A_FIRST_REVIEW_PRESENTATION_FINAL_v2.pptx` | **The approved First Review deck (22 slides)** — used as the reference for the final deck |
| `First-Review-Output\PATH_A_FIRST_REVIEW_PRESENTATION{,_FINAL,_BACKUP_pre-final-edit}.pptx` | Earlier iterations |
| `Zeroth Review - …pptx`, `Final Review - …pptx` | Pre-existing, left untouched |

> The brief refers to `ML_First_Review_Progress_10_Slides2.pptx`. **No file of
> that name exists in the project.** The 22-slide deck above was used instead.

## 10. Environments

| Path | Purpose |
|---|---|
| `.venv` | Existing research environment — **not modified** |
| `demo\.venv-demo` | Isolated demonstration environment (NEW) |
| `.venv-docs` | Document and figure build tooling (NEW) |

## 11. Large files excluded from the submission folder

| File | Size | Why it is needed |
|---|---|---|
| `historical_experiment_archive\cached_data\lobby2_test_fused_refined_0.5s.parquet` | 315 MB | Required to re-run `run_frozen_evaluation.py` and `prepare_demo_data.py` |
| `historical_experiment_archive\cached_data\fused_refined_0.5s_l1_window.parquet` | 296 MB | Lobby 1 training windows |
| `ML_COMPRESSED.zip` | 1.73 GB | Raw dataset archive |
| `outputs\cleaned_data.parquet` | large | Cleaned frame-level data |

These remain in the main project directory. `FINAL_SUBMISSION\FINAL_README.md`
documents their paths and the commands that use them.
