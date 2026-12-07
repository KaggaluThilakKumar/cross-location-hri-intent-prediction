"""
Scoring helpers: single-sample prediction, confusion-cell assignment and
aggregate metric computation.

All metric definitions follow the original research scripts exactly.  Most
importantly PR-AUC is the **trapezoidal area under the precision-recall
curve** (``sklearn.metrics.auc(recall, precision)``), which is what the frozen
value 0.2890 refers to -- not ``average_precision_score``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import DECISION_THRESHOLD, TARGET_COLUMN
from model_loader import FrozenModel


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict_proba(frozen: FrozenModel, df: pd.DataFrame) -> np.ndarray:
    """Positive-class probabilities for every row of ``df``.

    The feature matrix is indexed using the model's *own* stored column order,
    so column ordering in ``df`` is irrelevant, and the positive-class column
    is taken from ``model.classes_`` rather than assumed to be index 1.
    """
    X = df[frozen.feature_cols]
    proba = frozen.model.predict_proba(X)
    return np.asarray(proba)[:, frozen.positive_class_index]


def apply_threshold(proba: np.ndarray, threshold: float = DECISION_THRESHOLD) -> np.ndarray:
    """Frozen decision rule: predict the positive class when p >= threshold."""
    return (np.asarray(proba) >= threshold).astype(int)


def confusion_cell(y_true: int, y_pred: int) -> str:
    """Return 'TP' / 'TN' / 'FP' / 'FN' for a single sample."""
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 0:
        return "TN"
    if y_true == 0 and y_pred == 1:
        return "FP"
    return "FN"


CELL_DESCRIPTION = {
    "TP": "True Positive — interaction followed, and the model predicted it.",
    "TN": "True Negative — no interaction followed, and the model predicted none.",
    "FP": "False Positive — the model predicted interaction, but none followed.",
    "FN": "False Negative — interaction followed, but the model did not predict it.",
}


@dataclass
class SamplePrediction:
    row_index: int
    seq_id: str
    pid: object
    probability: float
    predicted_class: int
    true_class: int
    cell: str
    correct: bool
    threshold: float
    frozen_probability: float | None = None

    @property
    def probability_delta(self) -> float | None:
        """Difference between live inference and the stored frozen prediction."""
        if self.frozen_probability is None:
            return None
        return float(self.probability - self.frozen_probability)


def predict_sample(
    frozen: FrozenModel,
    df: pd.DataFrame,
    row_index: int,
    threshold: float = DECISION_THRESHOLD,
) -> SamplePrediction:
    """Score exactly one row of ``df`` (positional index) with the frozen model."""
    row = df.iloc[[row_index]]
    proba = float(predict_proba(frozen, row)[0])
    y_pred = int(proba >= threshold)
    y_true = int(row[TARGET_COLUMN].iloc[0])

    frozen_prob = None
    if "frozen_y_prob" in row.columns:
        value = row["frozen_y_prob"].iloc[0]
        if pd.notna(value):
            frozen_prob = float(value)

    return SamplePrediction(
        row_index=int(row_index),
        seq_id=str(row["seq_id"].iloc[0]),
        pid=row["pid"].iloc[0],
        probability=proba,
        predicted_class=y_pred,
        true_class=y_true,
        cell=confusion_cell(y_true, y_pred),
        correct=y_pred == y_true,
        threshold=threshold,
        frozen_probability=frozen_prob,
    )


def sample_feature_table(frozen: FrozenModel, df: pd.DataFrame, row_index: int) -> pd.DataFrame:
    """The 1,053 input values of one sample, organised as 351 x (mean/std/delta).

    Returning the *structure* rather than a flat list makes the temporal
    representation visible, which is the point the panel is making.
    """
    row = df.iloc[row_index]
    records = []
    for base in frozen.base_features:
        records.append(
            {
                "base_feature": base,
                "mean": float(row[f"{base}__mean"]),
                "std": float(row[f"{base}__std"]),
                "delta": float(row[f"{base}__delta"]),
            }
        )
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------
def pr_auc_trapezoid(y_true, y_prob) -> float:
    """PR-AUC exactly as the research scripts computed it.

    ``precision_recall_curve`` followed by trapezoidal ``auc(recall,
    precision)``.  This is the definition behind the frozen value 0.2890.
    """
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    return float(auc(recall_curve, precision_curve))


def compute_metrics(y_true, y_prob, threshold: float = DECISION_THRESHOLD) -> dict:
    """Full metric set for a set of probabilities, using the frozen definitions."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = apply_threshold(y_prob, threshold)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pr_auc": pr_auc_trapezoid(y_true, y_prob),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "threshold": float(threshold),
    }


def curve_points(y_true, y_prob):
    """Precision-recall and ROC curve points for the visualisation panel."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "precision": precision_curve,
        "recall": recall_curve,
        "fpr": fpr,
        "tpr": tpr,
        "positive_rate": float(y_true.mean()),
    }
