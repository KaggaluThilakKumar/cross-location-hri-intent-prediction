"""
Loading and validation of the frozen model, the feature interface and the
Lobby 2 evaluation data.

Design rule: every assumption is *checked*, not assumed.  In particular the
positive-class column of ``predict_proba`` is resolved from ``model.classes_``
rather than hard-coded to index 1.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import (
    FEATURE_IMPORTANCE_CSV,
    FEATURE_RECOVERY_PATH,
    FROZEN_CONFIG_PATH,
    FROZEN_PREDICTIONS_CSV,
    LOBBY2_FULL_PARQUET,
    META_COLUMNS,
    MODEL_PATH,
    N_BASE_FEATURES,
    N_INPUT_FEATURES,
    PREDICTIONS_SLIM_PARQUET,
    SAMPLE_BUNDLE_META,
    SAMPLE_BUNDLE_PARQUET,
    TARGET_COLUMN,
    TEMPORAL_SUFFIXES,
)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class FrozenModel:
    """The frozen Candidate-B model plus its validated feature interface."""

    model: object
    feature_cols: list[str]
    base_features: list[str]
    positive_class_index: int
    metadata: dict = field(default_factory=dict)
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    @property
    def n_features(self) -> int:
        return len(self.feature_cols)


def _record(checks, name, passed, detail=""):
    checks.append((name, bool(passed), detail))
    return passed


def load_frozen_model(model_path: Path = MODEL_PATH) -> FrozenModel:
    """Load the frozen model bundle and validate its feature interface.

    Raises
    ------
    RuntimeError
        If any structural check fails.  The demo must never silently fall back
        to a differently-shaped model.
    """
    checks: list[tuple[str, bool, str]] = []

    if not model_path.exists():
        raise FileNotFoundError(f"Frozen model not found: {model_path}")

    # XGBoost warns when unpickling a model serialised by an older minor
    # version.  The prediction values are verified separately against the
    # frozen predictions file, so the warning is informational here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundle = joblib.load(model_path)

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise RuntimeError(
            f"Unexpected model artifact structure in {model_path}: "
            f"{type(bundle)!r}. Expected a dict containing a 'model' key."
        )

    model = bundle["model"]
    feature_cols = list(bundle["feature_cols"])

    _record(
        checks,
        "Model artifact is the expected bundle (model + feature_cols)",
        True,
        f"keys = {sorted(bundle.keys())}",
    )
    _record(
        checks,
        f"Model declares {N_INPUT_FEATURES} input features",
        len(feature_cols) == N_INPUT_FEATURES,
        f"len(feature_cols) = {len(feature_cols)}",
    )

    n_in = getattr(model, "n_features_in_", None)
    _record(
        checks,
        "model.n_features_in_ agrees with stored feature_cols",
        n_in == len(feature_cols),
        f"n_features_in_ = {n_in}",
    )

    # ---- positive class resolution (never assume column 1) ----------------
    classes = np.asarray(getattr(model, "classes_", np.array([0, 1])))
    matches = np.where(classes == 1)[0]
    if matches.size != 1:
        raise RuntimeError(
            f"Cannot resolve the positive class from model.classes_={classes!r}"
        )
    positive_class_index = int(matches[0])
    _record(
        checks,
        "Positive class located in model.classes_",
        True,
        f"classes_ = {classes.tolist()}, positive-class column = "
        f"{positive_class_index}",
    )

    # ---- feature-interface cross-check against the Phase 2 recovery -------
    base_features = load_base_feature_names()
    expected = [f"{c}{sfx}" for sfx in TEMPORAL_SUFFIXES for c in base_features]
    _record(
        checks,
        "Phase-2 reconstructed 1,053-column list matches the model's own "
        "feature_cols exactly (same names, same order)",
        expected == feature_cols,
        f"{N_BASE_FEATURES} base features x {len(TEMPORAL_SUFFIXES)} temporal "
        f"representations",
    )

    metadata = {
        "window_name": bundle.get("window_name"),
        "classifier_name": bundle.get("classifier_name"),
        "feature_group": bundle.get("feature_group"),
        "n_estimators": getattr(model, "n_estimators", None),
        "max_depth": getattr(model, "max_depth", None),
        "learning_rate": getattr(model, "learning_rate", None),
        "eval_metric": getattr(model, "eval_metric", None),
        "random_state": getattr(model, "random_state", None),
        "scale_pos_weight": getattr(model, "scale_pos_weight", None),
        "classes_": classes.tolist(),
    }

    failed = [name for name, ok, _ in checks if not ok]
    if failed:
        raise RuntimeError(
            "Frozen-model validation failed: " + "; ".join(failed)
        )

    return FrozenModel(
        model=model,
        feature_cols=feature_cols,
        base_features=base_features,
        positive_class_index=positive_class_index,
        metadata=metadata,
        checks=checks,
    )


def load_base_feature_names(path: Path = FEATURE_RECOVERY_PATH) -> list[str]:
    """Return the 351 reconstructed base feature names (Phase 2)."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    names = list(payload["retained_feature_names"])
    if len(names) != N_BASE_FEATURES:
        raise RuntimeError(
            f"Expected {N_BASE_FEATURES} reconstructed base features, "
            f"got {len(names)} from {path}"
        )
    return names


def load_frozen_config(path: Path = FROZEN_CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_feature_importance(path: Path = FEATURE_IMPORTANCE_CSV):
    """Top-20 feature importance of the frozen model, if the file exists."""
    if not Path(path).exists():
        return None
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_frozen_predictions(path: Path = FROZEN_PREDICTIONS_CSV) -> pd.DataFrame:
    """The 55,042-row frozen prediction record (seq_id, pid, label, y_prob)."""
    return pd.read_csv(path)


def load_predictions_slim(path: Path = PREDICTIONS_SLIM_PARQUET) -> pd.DataFrame:
    """Prepared aggregate table written by ``prepare_demo_data.py``.

    Falls back to the original CSV when the prepared file is absent, so the
    demo still works on a fresh checkout before preparation has been run.
    """
    if Path(path).exists():
        return pd.read_parquet(path)
    return load_frozen_predictions()


def load_sample_bundle(
    parquet: Path = SAMPLE_BUNDLE_PARQUET,
) -> tuple[pd.DataFrame, dict]:
    """Load the prepared demo sample bundle and its metadata."""
    if not Path(parquet).exists():
        raise FileNotFoundError(
            f"Demo sample bundle not found: {parquet}\n"
            "Run:  python prepare_demo_data.py"
        )
    df = pd.read_parquet(parquet)
    meta = {}
    if Path(SAMPLE_BUNDLE_META).exists():
        with open(SAMPLE_BUNDLE_META, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    return df, meta


def load_lobby2_full(columns: list[str] | None = None) -> pd.DataFrame:
    """Load the full 315 MB Lobby 2 cached evaluation parquet.

    Only used by the preparation script and the test suite -- the Streamlit
    app deliberately never touches this file at runtime.
    """
    if not LOBBY2_FULL_PARQUET.exists():
        raise FileNotFoundError(
            f"Lobby 2 cached evaluation set not found: {LOBBY2_FULL_PARQUET}"
        )
    return pd.read_parquet(LOBBY2_FULL_PARQUET, columns=columns)


def required_columns(frozen: FrozenModel) -> list[str]:
    return list(frozen.feature_cols) + list(META_COLUMNS)


def validate_dataframe(df: pd.DataFrame, frozen: FrozenModel) -> list[tuple[str, bool, str]]:
    """Structural checks on a dataframe that is about to be scored."""
    checks: list[tuple[str, bool, str]] = []
    missing = [c for c in frozen.feature_cols if c not in df.columns]
    _record(
        checks,
        "All 1,053 model input columns present",
        not missing,
        f"{len(missing)} missing" if missing else "0 missing",
    )
    missing_meta = [c for c in META_COLUMNS if c not in df.columns]
    _record(
        checks,
        "Metadata columns present (seq_id, pid, future_interaction)",
        not missing_meta,
        f"missing: {missing_meta}" if missing_meta else "all present",
    )
    if not missing:
        n_nan = int(df[frozen.feature_cols].isna().to_numpy().sum())
        _record(
            checks,
            "No missing values in the model input matrix",
            n_nan == 0,
            f"{n_nan} NaN cells",
        )
    if TARGET_COLUMN in df.columns:
        vals = sorted(pd.unique(df[TARGET_COLUMN].dropna()).tolist())
        _record(
            checks,
            "Target column is binary {0, 1}",
            set(vals).issubset({0, 1}),
            f"observed values = {vals}",
        )
    return checks
