# historical_experiment_archive — what this is

This folder is a **read-only backup** of scripts and cached data that, until 2026-11-05, existed only in a temporary Linux bridge environment (`~/scratch_ml`) used during an earlier audit session — not inside this project folder at all, and not covered by any of your normal backups. It was copied here so that evidence doesn't disappear if that bridge environment is ever reset.

**Nothing in the main project (`outputs/`, `.venv`, the dataset, any original script) was changed to create this folder.** Every file below was verified byte-identical (SHA-256) to its source immediately after copying.

## scripts/
The actual code that produced the frozen Oct-5 configuration — none of this exists in the top-level `ML/*.py` scripts, which only implement the earlier, superseded mean-only-window pipeline:
- `final_lobby2_eval.py` — the script that generated the live `outputs/lobby2_test_predictions.csv` (loads Candidate B, applies it to the cached 1,053-feature Lobby-2 parquet).
- `build_lobby2_test_window.py` — builds that cached Lobby-2 test parquet from `cleaned_data.parquet`.
- `threshold_sweep_l1.py`, `cv_threshold_check.py` — the Lobby-1-only classification-threshold selection (produced the 0.4 threshold).
- `cv_lobby1_only.py` — Lobby-1-only CV used for model/config comparison.
- `seed_robustness.py`, `seed_robustness_p04.py` — the 5-seed robustness check.
- `mean_std_ablation.py`, `mean_only_refined_ablation.py`, `make_fig4_controlled.py` — the temporal-representation ablation (mean vs mean+std vs mean+std+delta).
- `failure_case_analysis.py` — generated the 8 real TP/FP/FN examples.
- `inference_latency.py` — the historical latency benchmark (0.052/0.220/0.272 ms).
- `append_results.py` — contains the full corrected RESULTS.md narrative (Sections 14-23) that was **never actually appended to the live `outputs/RESULTS.md`** — see `PATH_A_VERIFIED_RESULTS_REPORT.md` for why this matters.
- `run_temporal.py`, `run_full45.py` — the temporal-grid and 45-model-grid training drivers.
- `pathA_dup_check.py`, `pathA_stage3_verify.py` — this audit's own independent verification scripts (Stage 3).

## results/
Small CSV/JSON/NPY outputs from the scripts above: `selected_threshold.json` (the 0.4 threshold + its CV numbers), `threshold_sweep_summary.csv`/`threshold_sweep_folds.csv`, `seed_robustness_results*.csv`, `cv_lobby1_results.csv`, `cv_threshold_results.csv`, `temporal_results.csv`, `full45_results.csv`, and the raw `lobby2_test_yprob.npy`/`lobby2_test_ytrue.npy` arrays.

## cached_data/
The two large parquet caches needed to independently re-run the frozen evaluation without re-deriving features from scratch:
- `fused_refined_0.5s_l1_window.parquet` (296 MB) — Lobby-1, 1,053-feature windows.
- `lobby2_test_fused_refined_0.5s.parquet` (315 MB) — Lobby-2 test set, 1,053-feature windows, row-order-aligned with `outputs/lobby2_test_predictions.csv`.

## models/
`mean_std_only_fused_0.5s_XGBoost.joblib` — a unique ablation model (mean+std only, no delta) used in the temporal-representation ablation. Not duplicated anywhere else.

## What was deliberately NOT copied (and why)
- `scratch_ml/models/` and `scratch_ml/models_full45/` — confirmed identical (by filename listing and, for the frozen model, by SHA-256) to what already lives safely in this project's own `outputs/models_temporal/` and `outputs/models_full45/`. Copying them again would be redundant.
- `scratch_ml/windows_temporal/fused_refined_2.0s_temporal.parquet` (560 MB) — a 2.0s-window ablation cache, not part of the frozen 0.5s configuration and not needed to reproduce it. If you want it archived too, it can be added later — just ask.
