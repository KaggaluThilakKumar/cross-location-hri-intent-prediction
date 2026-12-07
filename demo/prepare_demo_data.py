"""
Build the demo's own small data bundle from the research artifacts.

Why this exists
---------------
The full Lobby 2 cached evaluation set is a 315 MB parquet with 1,053 feature
columns and 55,042 rows.  Loading it inside a Streamlit session is slow and
memory-hungry, and copying it into a submission folder is wasteful.

This script therefore produces two small, demo-owned files:

1. ``data/lobby2_demo_samples.parquet`` -- a stratified sample of real Lobby 2
   rows (equal numbers of TP / TN / FP / FN cases under the frozen model),
   carrying all 1,053 real feature values plus the stored frozen probability
   for each row.  Sample-level prediction in the app runs the real frozen
   model on these real feature vectors.

2. ``data/lobby2_frozen_predictions.parquet`` -- the complete 55,042-row frozen
   prediction record, so the aggregate evaluation panel reports metrics over
   the **entire** held-out Lobby 2 set, not over the sample.

Nothing in ``outputs/`` or ``historical_experiment_archive/`` is modified; both
are opened read-only.

Usage
-----
    python prepare_demo_data.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (
    DECISION_THRESHOLD,
    DEMO_DATA_DIR,
    LOBBY2_FULL_PARQUET,
    META_COLUMNS,
    PREDICTIONS_SLIM_PARQUET,
    REFERENCE_CONFUSION,
    REFERENCE_METRICS,
    REFERENCE_N_SAMPLES,
    SAMPLE_BUNDLE_META,
    SAMPLE_BUNDLE_PARQUET,
    SAMPLES_PER_CELL,
    TARGET_COLUMN,
)
from model_loader import load_frozen_model, load_frozen_predictions, validate_dataframe
from prediction import apply_threshold, compute_metrics, confusion_cell, predict_proba

RANDOM_SEED = 42


def main() -> int:
    print("=" * 72)
    print("Preparing demo data bundle (read-only on all research artifacts)")
    print("=" * 72)

    DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. frozen model -------------------------------------------------
    frozen = load_frozen_model()
    print(f"\n[1] Frozen model loaded: {frozen.metadata['classifier_name']} "
          f"/ {frozen.metadata['feature_group']} / {frozen.metadata['window_name']}")
    for name, ok, detail in frozen.checks:
        print(f"    [{'OK' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    # ---- 2. frozen predictions ------------------------------------------
    preds = load_frozen_predictions()
    print(f"\n[2] Frozen predictions: {preds.shape[0]:,} rows, columns={list(preds.columns)}")
    if len(preds) != REFERENCE_N_SAMPLES:
        print(f"    WARNING: expected {REFERENCE_N_SAMPLES:,} rows")

    y_true_all = preds[TARGET_COLUMN].to_numpy().astype(int)
    y_prob_all = preds["y_prob"].to_numpy(dtype=float)
    y_pred_all = apply_threshold(y_prob_all, DECISION_THRESHOLD)

    agg = compute_metrics(y_true_all, y_prob_all, DECISION_THRESHOLD)
    print("\n[3] Aggregate metrics recomputed from the frozen predictions:")
    ok_all = True
    for key, ref in REFERENCE_METRICS.items():
        got = round(agg[key], 4)
        match = abs(got - ref) < 1e-9
        ok_all &= match
        print(f"    {key:>10s} = {got:.4f}   reference {ref:.4f}   "
              f"{'MATCH' if match else 'MISMATCH'}")
    for key, ref in REFERENCE_CONFUSION.items():
        got = agg[key]
        match = got == ref
        ok_all &= match
        print(f"    {key:>10s} = {got:<8d} reference {ref:<8d} "
              f"{'MATCH' if match else 'MISMATCH'}")
    if not ok_all:
        print("\n    ERROR: aggregate metrics do not reproduce the frozen reference.")
        print("    Refusing to write the demo bundle.")
        return 1

    slim = preds.copy()
    slim["y_pred"] = y_pred_all
    slim["cell"] = [confusion_cell(t, p) for t, p in zip(y_true_all, y_pred_all)]
    slim["row_index"] = np.arange(len(slim))
    slim.to_parquet(PREDICTIONS_SLIM_PARQUET, index=False)
    print(f"\n[4] Wrote {PREDICTIONS_SLIM_PARQUET.name} "
          f"({PREDICTIONS_SLIM_PARQUET.stat().st_size / 1e6:.1f} MB)")

    # ---- 3. stratified sample selection ---------------------------------
    rng = np.random.default_rng(RANDOM_SEED)
    chosen: list[int] = []
    per_cell_counts = {}
    for cell in ["TP", "TN", "FP", "FN"]:
        idx = slim.index[slim["cell"] == cell].to_numpy()
        take = min(SAMPLES_PER_CELL, len(idx))
        picked = rng.choice(idx, size=take, replace=False)
        chosen.extend(sorted(picked.tolist()))
        per_cell_counts[cell] = int(take)
    chosen = sorted(chosen)
    print(f"\n[5] Selected {len(chosen)} stratified samples: {per_cell_counts}")

    # ---- 4. pull those real feature rows from the full parquet ----------
    needed = list(frozen.feature_cols) + list(META_COLUMNS)
    print(f"\n[6] Reading {LOBBY2_FULL_PARQUET.name} "
          f"({LOBBY2_FULL_PARQUET.stat().st_size / 1e6:.0f} MB) ...")
    full = pd.read_parquet(LOBBY2_FULL_PARQUET, columns=needed)
    print(f"    loaded {full.shape[0]:,} x {full.shape[1]:,}")

    # Row-order alignment between the cached parquet and the predictions file
    # is an assumption the whole demo rests on, so it is verified here.
    aligned = (
        full["seq_id"].astype(str).to_numpy() == preds["seq_id"].astype(str).to_numpy()
    ).all() and (full["pid"].to_numpy() == preds["pid"].to_numpy()).all()
    print(f"    row-order alignment with frozen predictions: "
          f"{'VERIFIED' if aligned else 'FAILED'}")
    if not aligned:
        print("    ERROR: cached parquet and frozen predictions are not row-aligned.")
        return 1

    sample = full.iloc[chosen].copy().reset_index(drop=True)
    sample["frozen_y_prob"] = preds["y_prob"].to_numpy()[chosen]
    sample["frozen_cell"] = slim["cell"].to_numpy()[chosen]
    sample["source_row_index"] = np.array(chosen, dtype=np.int64)

    for name, ok, detail in validate_dataframe(sample, frozen):
        print(f"    [{'OK' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    # ---- 5. live re-scoring of the sampled rows -------------------------
    live = predict_proba(frozen, sample)
    diff = np.abs(live - sample["frozen_y_prob"].to_numpy())
    print(f"\n[7] Live re-scoring of the {len(sample)} sampled rows:")
    print(f"    max |live - frozen| = {diff.max():.6e}")
    print(f"    mean|live - frozen| = {diff.mean():.6e}")
    agree = (apply_threshold(live) == apply_threshold(sample['frozen_y_prob'].to_numpy())).mean()
    print(f"    decision agreement at threshold {DECISION_THRESHOLD}: {agree * 100:.4f}%")

    sample.to_parquet(SAMPLE_BUNDLE_PARQUET, index=False)
    size_mb = SAMPLE_BUNDLE_PARQUET.stat().st_size / 1e6
    print(f"\n[8] Wrote {SAMPLE_BUNDLE_PARQUET.name} ({size_mb:.1f} MB)")

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_parquet": str(LOBBY2_FULL_PARQUET),
        "source_predictions": "outputs/lobby2_test_predictions.csv",
        "random_seed": RANDOM_SEED,
        "samples_per_cell_requested": SAMPLES_PER_CELL,
        "samples_per_cell_actual": per_cell_counts,
        "n_samples": int(len(sample)),
        "n_feature_columns": int(len(frozen.feature_cols)),
        "decision_threshold": DECISION_THRESHOLD,
        "max_abs_prob_diff_live_vs_frozen": float(diff.max()),
        "mean_abs_prob_diff_live_vs_frozen": float(diff.mean()),
        "decision_agreement": float(agree),
        "aggregate_metrics_full_lobby2": {k: round(agg[k], 6) for k in
                                          ["f1", "precision", "recall", "pr_auc", "roc_auc"]},
        "aggregate_confusion_full_lobby2": {k: agg[k] for k in ["tn", "fp", "fn", "tp"]},
        "note": (
            "Sample rows carry real 1,053-dimensional feature vectors taken "
            "verbatim from the Lobby 2 cached evaluation set. Aggregate metrics "
            "are computed over all 55,042 held-out rows, not over this sample."
        ),
    }
    with open(SAMPLE_BUNDLE_META, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"    Wrote {SAMPLE_BUNDLE_META.name}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
