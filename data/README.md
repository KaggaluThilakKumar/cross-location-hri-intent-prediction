# Large data files

Nine files in this project are larger than GitHub's hard 100 MB per-file
limit, 3.78 GB in total. They are **not** in this folder and **not** in the
repository. They remain in the original project directory:

```
C:\Users\kagga\OneDrive\Documents\Desktop\ML
```

| File | Size | What it is |
|---|---:|---|
| `ML_COMPRESSED.zip` | 1,652 MB | Raw PAR-D / Shutter Interaction Dataset archive |
| `outputs\cleaned_data.parquet` | 491 MB | Cleaned, 5 Hz-resampled frames for both lobbies |
| `historical_experiment_archive\cached_data\lobby2_test_fused_refined_0.5s.parquet` | 314 MB | Held-out Lobby 2 evaluation set, 55,042 x 1,053 |
| `historical_experiment_archive\cached_data\fused_refined_0.5s_l1_window.parquet` | 296 MB | Lobby 1 training windows, same feature interface |
| `outputs\windows\window_0.5s.parquet` | 227 MB | Windowed features, 0.5 s |
| `outputs\windows\window_1.0s.parquet` | 220 MB | Windowed features, 1.0 s |
| `outputs\windows\window_2.0s.parquet` | 205 MB | Windowed features, 2.0 s |
| `outputs\windows\window_3.0s.parquet` | 191 MB | Windowed features, 3.0 s |
| `outputs\windows\window_4.0s.parquet` | 181 MB | Windowed features, 4.0 s |

## What still works without them

Everything needed for the final presentation:

- The **Streamlit demonstration** runs from its own 7.8 MB bundle in
  `demo\data\`, which is committed. It never opens the large parquets.
- The **paper, report and presentation** are built and included as PDF, Word
  and PowerPoint.
- All **recorded results** — metrics, confusion matrices, cross-validation
  folds, the Phase 8 sweep, feature importances, latency — are committed as
  small CSV and JSON files under `outputs\` and
  `outputs_lobby1_pruning_sweep\`.
- The **frozen model** itself (370 KB) is committed at
  `outputs\models_full45\fused_refined_0.5s_XGBoost.joblib`.

## What needs them

Re-running the pipeline from data rather than reading the recorded results:

| Script | Needs |
|---|---|
| `src\run_frozen_evaluation.py` | the Lobby 2 cached parquet |
| `src\lobby1_only_pruning_sweep.py` | `cleaned_data.parquet` |
| `src\load_data.py`, `src\windows.py` | the raw archive |

To bring the two reproduction caches in, run this from the repository root
in PowerShell:

```powershell
$old = "C:\Users\kagga\OneDrive\Documents\Desktop\ML"; New-Item -ItemType Directory -Force "historical_experiment_archive\cached_data" | Out-Null; Copy-Item "$old\historical_experiment_archive\cached_data\*.parquet" "historical_experiment_archive\cached_data\"; Copy-Item "$old\outputs\cleaned_data.parquet" "outputs\"
```

That is 1.1 GB. `.gitignore` already excludes those paths, so they cannot be
committed by accident. Note that this folder sits inside OneDrive, so copying
them here also queues a 1.1 GB upload to your OneDrive account.

If you want the data available to others, a 100 MB-plus file needs Git LFS
(the free tier gives 1 GB of storage and 1 GB of bandwidth a month, which is
not enough here) or an external host such as Zenodo, Google Drive, or the
dataset's own distribution page.
