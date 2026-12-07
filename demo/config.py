"""
Central configuration for the Cross-Location HRI Interaction-Prediction demo.

Every value here mirrors the FROZEN research configuration recorded in
``outputs/final_frozen_config.json``.  Nothing in this file may be changed to
"make results match" -- it exists so that the demo and the frozen experiment
cannot silently drift apart.

The demo is a READ-ONLY consumer of the research artifacts.  It never writes
into ``outputs/`` or ``historical_experiment_archive/``.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# demo/ normally lives directly inside the main project directory.  It is also
# shipped inside FINAL_SUBMISSION/03_Demo_Application/, where the research
# artifacts sit beside it in 05_Research_Results/ instead of in outputs/ and
# historical_experiment_archive/.  Each artifact is therefore resolved against
# a list of candidate locations rather than one fixed path, so the same code
# runs unchanged from either layout.
DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parent

# An explicit override wins over everything, for an unusual layout.
_ENV_ROOT = os.environ.get("HRI_PROJECT_ROOT")
_ROOTS = [Path(_ENV_ROOT).resolve()] if _ENV_ROOT else []
_ROOTS.append(PROJECT_ROOT)

ARCHIVE_DIR = PROJECT_ROOT / "historical_experiment_archive"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = PROJECT_ROOT / "05_Research_Results"  # submission layout


def _resolve(*relative_paths: str) -> Path:
    """First existing candidate, else the first candidate.

    Returning the first candidate when nothing exists keeps error messages
    pointing at the expected location rather than at a fallback.
    """
    candidates = [root / rel for root in _ROOTS for rel in relative_paths]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


# Frozen model ("Candidate B").  Candidate A is never loaded by this demo.
MODEL_PATH = _resolve(
    "outputs/models_full45/fused_refined_0.5s_XGBoost.joblib",
    "05_Research_Results/frozen_model/fused_refined_0.5s_XGBoost.joblib",
)

# Phase 2 reconstructed 351-name base feature list.
FEATURE_RECOVERY_PATH = _resolve(
    "historical_experiment_archive/phase2_feature_recovery/"
    "fused_refined_reconstructed.json",
    "05_Research_Results/phase2_feature_recovery/fused_refined_reconstructed.json",
)

# Full Lobby 2 cached evaluation set (55,042 x 1,053 features). ~315 MB.
# Deliberately NOT shipped in the submission folder; the app never reads it at
# runtime, and prepare_demo_data.py reports clearly if it is absent.
LOBBY2_FULL_PARQUET = _resolve(
    "historical_experiment_archive/cached_data/"
    "lobby2_test_fused_refined_0.5s.parquet",
)

# Frozen per-row predictions produced on 2026-10-05 (the reference).
FROZEN_PREDICTIONS_CSV = _resolve(
    "outputs/lobby2_test_predictions.csv",
    "05_Research_Results/lobby2_test_predictions.csv",
)

# Phase 3 independently reproduced predictions.
PHASE3_PREDICTIONS_CSV = _resolve(
    "historical_experiment_archive/phase3_frozen_evaluation/"
    "run_frozen_evaluation_predictions.csv",
    "05_Research_Results/phase3_frozen_evaluation/"
    "run_frozen_evaluation_predictions.csv",
)

# Frozen configuration record.
FROZEN_CONFIG_PATH = _resolve(
    "outputs/final_frozen_config.json",
    "05_Research_Results/final_frozen_config.json",
)

# Top-20 feature importance of the frozen model (produced by the research run).
FEATURE_IMPORTANCE_CSV = _resolve(
    "outputs/frozen_model_feature_importance_top20.csv",
    "05_Research_Results/frozen_model_feature_importance_top20.csv",
)

# --------------------------------------------------------------------------
# Small research-record files used by the dataset and evaluation panels.
# All are shipped in the submission folder, so the demo reads real recorded
# values rather than restating numbers typed into the UI.
# --------------------------------------------------------------------------
BASELINE_CSV = _resolve(
    "outputs/majority_baseline_results.csv",
    "05_Research_Results/majority_baseline_results.csv",
)
RETENTION_JSON = _resolve(
    "outputs/retention_report.json",
    "05_Research_Results/retention_report.json",
)
SPLITS_JSON = _resolve(
    "outputs/splits.json",
    "05_Research_Results/splits.json",
)
TEMPORAL_ABLATION_CSV = _resolve(
    "outputs/temporal_ablation_3way.csv",
    "05_Research_Results/temporal_ablation_3way.csv",
)
GRID_PIVOT_CSV = _resolve(
    "outputs/full45_pivot_table.csv",
    "05_Research_Results/full45_pivot_table.csv",
)

# --------------------------------------------------------------------------
# Demo-owned data (written by prepare_demo_data.py, inside demo/ only)
# --------------------------------------------------------------------------
DEMO_DATA_DIR = DEMO_DIR / "data"
SAMPLE_BUNDLE_PARQUET = DEMO_DATA_DIR / "lobby2_demo_samples.parquet"
SAMPLE_BUNDLE_META = DEMO_DATA_DIR / "lobby2_demo_samples_meta.json"
# Lightweight copy of the frozen predictions, used for the aggregate panels so
# the demo can run without opening the 315 MB parquet.
PREDICTIONS_SLIM_PARQUET = DEMO_DATA_DIR / "lobby2_frozen_predictions.parquet"

# --------------------------------------------------------------------------
# Frozen model / evaluation constants
# --------------------------------------------------------------------------
TARGET_COLUMN = "future_interaction"
META_COLUMNS = ["seq_id", "pid", TARGET_COLUMN]

N_BASE_FEATURES = 351
TEMPORAL_SUFFIXES = ("__mean", "__std", "__delta")
N_INPUT_FEATURES = N_BASE_FEATURES * len(TEMPORAL_SUFFIXES)  # 1053

DECISION_THRESHOLD = 0.4
OBSERVATION_WINDOW_SEC = 0.5
FEATURE_GROUP = "fused_refined"
ORIENTATION_PRUNE_THRESHOLD = 0.6

# Verified Lobby 2 reference results (see outputs/final_frozen_config.json and
# PATH_A_PHASE3_EVALUATION_REPORT.md).  Rounded to 4 decimals exactly as the
# research scripts reported them.
#
# NOTE ON PR-AUC: this project defines PR-AUC as the trapezoidal area under the
# precision-recall curve, i.e. sklearn ``auc(recall, precision)``.  That is what
# the original scripts computed and what 0.2890 refers to.  sklearn's
# ``average_precision_score`` is a *different* estimator of the same quantity
# and returns 0.2892 on the identical probabilities.  The demo uses the
# project's own definition so that its numbers match the frozen record.
REFERENCE_METRICS = {
    "f1": 0.3371,
    "precision": 0.3135,
    "recall": 0.3645,
    "pr_auc": 0.2890,
    "roc_auc": 0.8801,
}

REFERENCE_CONFUSION = {"tn": 50252, "fp": 2126, "fn": 1693, "tp": 971}
REFERENCE_N_SAMPLES = 55042

# Number of samples drawn per confusion-matrix cell for the demo bundle.
SAMPLES_PER_CELL = 300

# --------------------------------------------------------------------------
# Standing disclosures shown in the UI (kept here so the demo, the report and
# the presentation cannot disagree with each other).
# --------------------------------------------------------------------------
DISCLAIMER_OFFLINE = (
    "This demonstration is an **offline replay of held-out Lobby 2 dataset "
    "samples**. It is not connected to a robot, a camera, or any live sensor, "
    "and no real-time deployment is claimed."
)

DISCLAIMER_LABEL = (
    "`future_interaction` is an **observable dataset label** used as a proxy "
    "for upcoming human-robot interaction. It is not a direct measurement of "
    "human psychological intent."
)

DISCLAIMER_PRUNING = (
    "The orientation-pruning threshold of 0.6 was chosen after Lobby 2 had "
    "already been examined during an earlier exploratory stage. Lobby 2 was "
    "therefore **not fully untouched** during model development, which weakens "
    "the strength of the cross-location generalization claim."
)

# Phase 8 — the leakage-controlled re-run of the pruning decision. Wording is
# deliberately identical in substance to report Section 21.2, the presentation
# and the final audit, so the four surfaces cannot drift apart.
DISCLAIMER_PHASE8 = (
    "A later investigation (Phase 8) re-ran the pruning-threshold decision "
    "using **Lobby 1 alone** — ten candidate thresholds, five seeds, "
    "250 cross-validation fits. Threshold 0.6 was never significantly worse "
    "than any alternative, and thresholds from 0.4 upward were statistically "
    "indistinguishable from one another; only the aggressive thresholds 0.2 "
    "and 0.3 were significantly worse. This **supports the competitiveness** "
    "of 0.6 — it does **not** prove 0.6 was uniquely optimal, and it does "
    "**not** eliminate the original selection bias."
)

DISCLAIMER_LOBBY_SHIFT = (
    "The pruning criterion itself is **not** independent of Lobby 2. "
    "`lobby_shift` is defined as the standardized mean difference of a "
    "feature's distribution **between Lobby 1 and Lobby 2**, so it uses Lobby 2 "
    "feature-distribution information by construction. Phase 8 controlled only "
    "the **threshold value** applied to that statistic, not the statistic."
)
