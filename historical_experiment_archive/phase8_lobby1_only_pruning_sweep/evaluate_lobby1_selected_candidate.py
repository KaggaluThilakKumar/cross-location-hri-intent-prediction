r"""
Train and evaluate the candidate selected by the Lobby-1-only pruning sweep.

RUN THIS ONLY AFTER ``lobby1_only_pruning_sweep.py`` has completed and its
selection has been documented.  It reads the selected threshold from that
sweep's report rather than taking it as an argument, so the configuration
evaluated here is exactly the one the Lobby-1-only procedure chose.

WHAT THIS IS
------------
A **separate experimental candidate**, evaluated once on Lobby 2.  It is not a
replacement for, or a re-validation of, the frozen Candidate B model.  The
frozen model, its predictions, its configuration and its reported results are
opened read-only and are never modified.

HONEST ACCOUNTING OF LOBBY 2 EXPOSURE
-------------------------------------
Running this script adds one further scored pass over Lobby 2, on top of:

  1. the earlier exploratory stage, in which Lobby 2 F1 informed the original
     0.6 pruning decision, and
  2. the single frozen evaluation of 2026-10-05.

This script performs touch 3.  The threshold it evaluates was selected without
reading any Lobby 2 label, prediction or metric, so this pass is a genuine
held-out evaluation *of that selection*; it does not retroactively make
touches 1 and 2 clean.

Training protocol is identical to the frozen run (``run_full45.py``): fit on
the 192 Lobby 1 ``train_seq_ids`` only, with the same hyperparameters, and
score Lobby 2 at the frozen decision threshold of 0.4.

Usage
-----
    .\.venv\Scripts\python.exe evaluate_lobby1_selected_candidate.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import (
    auc, confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
SWEEP_OUT = ROOT / "outputs_lobby1_pruning_sweep"
OUT = SWEEP_OUT
ARCHIVE = ROOT / "historical_experiment_archive"

CLEANED = ROOT / "outputs" / "cleaned_data.parquet"
FEATURE_SETS = ROOT / "outputs" / "feature_sets.json"
DIAGNOSTICS = ROOT / "outputs" / "feature_diagnostics_v2.csv"
SPLITS = ROOT / "outputs" / "splits.json"
FROZEN_PREDICTIONS = ROOT / "outputs" / "lobby2_test_predictions.csv"
FROZEN_MODEL = ROOT / "outputs" / "models_full45" / "fused_refined_0.5s_XGBoost.joblib"
FROZEN_CONFIG = ROOT / "outputs" / "final_frozen_config.json"

WINDOW_ROWS = 3
DECISION_THRESHOLD = 0.4
SEED = 42

PROTECTED = [FROZEN_MODEL, FROZEN_PREDICTIONS, FROZEN_CONFIG]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pr_auc_trapezoid(y_true, y_prob) -> float:
    """PR-AUC exactly as every other script in this project computes it."""
    p, r, _ = precision_recall_curve(y_true, y_prob)
    return float(auc(r, p))


def build_windows(base_cols: list[str]) -> pd.DataFrame:
    """0.5 s mean/std/delta windows over BOTH lobbies, as run_full45.py does."""
    need = list(dict.fromkeys(
        base_cols + ["seq_id", "pid", "source_lobby", "future_interaction"]))
    df = pd.read_parquet(CLEANED, columns=need)
    mean_c, std_c, delta_c, meta = [], [], [], []
    for (seq_id, pid), track in df.groupby(["seq_id", "pid"], sort=False):
        if len(track) < WINDOW_ROWS:
            continue
        vals = track[base_cols].values.astype(np.float32)
        targets = track["future_interaction"].values
        lobby = track["source_lobby"].values[0]
        sw = sliding_window_view(vals, window_shape=WINDOW_ROWS, axis=0)
        mean_c.append(sw.mean(axis=2))
        std_c.append(sw.std(axis=2))
        delta_c.append(sw[:, :, -1] - sw[:, :, 0])
        tail = targets[WINDOW_ROWS - 1:]
        meta.extend(zip([seq_id] * sw.shape[0], [pid] * sw.shape[0],
                        [lobby] * sw.shape[0], tail.astype(int)))
    arr = np.concatenate([np.concatenate(mean_c, axis=0),
                          np.concatenate(std_c, axis=0),
                          np.concatenate(delta_c, axis=0)], axis=1)
    cols = ([f"{c}__mean" for c in base_cols] + [f"{c}__std" for c in base_cols]
            + [f"{c}__delta" for c in base_cols])
    meta_df = pd.DataFrame(
        meta, columns=["seq_id", "pid", "source_lobby", "future_interaction"])
    return pd.concat([meta_df, pd.DataFrame(arr, columns=cols)], axis=1)


def main() -> int:
    print("=" * 74)
    print("LOBBY-1-SELECTED CANDIDATE — single held-out Lobby 2 evaluation")
    print("=" * 74)

    report_path = SWEEP_OUT / "lobby1_pruning_sweep_report.json"
    if not report_path.exists():
        print(f"ERROR: {report_path} not found. Run the sweep first.")
        return 1
    sweep = json.loads(report_path.read_text())
    selected_label = sweep["result"]["selected_threshold"]
    print(f"\nSelected by the Lobby-1-only sweep: threshold {selected_label} "
          f"({sweep['result']['selected_n_base_features']} base features)")
    print(f"Its Lobby-1 CV mean F1 @ p=0.5: "
          f"{sweep['result']['selected_cv_mean_f1_p05']:.4f}")

    if sweep["result"]["frozen_0.6_independently_reselected"]:
        print("\nThe Lobby-1-only procedure re-selected 0.6, which is the "
              "frozen configuration.\nThe frozen Lobby 2 result already IS the "
              "evaluation of this candidate —\nno new Lobby 2 pass is needed, "
              "and running one would add an unnecessary\nthird touch of the "
              "held-out location. Stopping here by design.")
        return 0

    t_value = float(sweep["result"].get("selected_threshold_value", np.nan))
    if np.isnan(t_value):
        t_value = (np.inf if selected_label.startswith("inf")
                   else float(selected_label))

    before = {p: sha256(p) for p in PROTECTED if p.exists()}

    fused = json.loads(FEATURE_SETS.read_text())["fused"]
    diag = pd.read_csv(DIAGNOSTICS)
    shift = dict(zip(diag.feature, diag.lobby_shift.astype(float)))
    base_cols = [c for c in fused if shift[c] <= t_value]
    print(f"\nFeature set: {len(base_cols)} base -> {len(base_cols) * 3} inputs")

    splits = json.loads(SPLITS.read_text())
    train_ids = set(str(s) for s in splits["train_seq_ids"])
    test_ids = set(str(s) for s in splits["test_seq_ids"])

    print("\n[1] Building 0.5 s windows (both lobbies) ...")
    t0 = time.time()
    win = build_windows(base_cols)
    win["seq_id"] = win["seq_id"].astype(str)
    print(f"    {win.shape[0]:,} windows ({time.time() - t0:.0f}s)")

    feat_cols = [c for c in win.columns
                 if c not in ("seq_id", "pid", "source_lobby", "future_interaction")]
    train_df = win[win.seq_id.isin(train_ids)]
    test_df = win[win.seq_id.isin(test_ids)]
    print(f"    train windows: {len(train_df):,} "
          f"({train_df.future_interaction.sum():,} positive)")
    print(f"    Lobby 2 test windows: {len(test_df):,} "
          f"({test_df.future_interaction.sum():,} positive)")

    X_tr = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = train_df.future_interaction.to_numpy().astype(int)
    X_te = test_df[feat_cols].to_numpy(dtype=np.float32)
    y_te = test_df.future_interaction.to_numpy().astype(int)

    n_pos, n_neg = int((y_tr == 1).sum()), int((y_tr == 0).sum())
    spw = n_neg / n_pos
    print(f"\n[2] Training XGBoost (scale_pos_weight = {spw:.4f}) ...")
    t0 = time.time()
    clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                        scale_pos_weight=spw, eval_metric="logloss",
                        random_state=SEED, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    print(f"    trained in {time.time() - t0:.0f}s")

    print("\n[3] Scoring Lobby 2 — one pass, no tuning ...")
    pos_idx = int(np.where(clf.classes_ == 1)[0][0])
    prob = clf.predict_proba(X_te)[:, pos_idx]
    pred = (prob >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    new = {
        "positive_F1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
        "PR_AUC": round(pr_auc_trapezoid(y_te, prob), 4),
        "ROC_AUC": round(float(roc_auc_score(y_te, prob)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_samples": int(len(y_te)), "n_positive": int(y_te.sum()),
    }

    frozen = json.loads(FROZEN_CONFIG.read_text())["final_result_threshold_0.4"]
    print(f"\n{'metric':<14}{'frozen (0.6)':>14}{'candidate':>14}{'difference':>14}")
    print("-" * 56)
    for k in ["positive_F1", "precision", "recall", "PR_AUC", "ROC_AUC"]:
        d = new[k] - frozen[k]
        print(f"{k:<14}{frozen[k]:>14.4f}{new[k]:>14.4f}{d:>+14.4f}")
    for k in ["tn", "fp", "fn", "tp"]:
        d = new[k] - frozen[k]
        print(f"{k:<14}{frozen[k]:>14,}{new[k]:>14,}{d:>+14,}")

    after = {p: sha256(p) for p in before}
    untouched = all(before[p] == after[p] for p in before)
    print(f"\n[4] Frozen artifacts unchanged: {'YES' if untouched else 'NO'}")
    for p in before:
        print(f"    {before[p][:16]}…  {p.name}  "
              f"{'unchanged' if before[p] == after[p] else 'CHANGED'}")

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "seq_id": test_df.seq_id.to_numpy(),
        "pid": test_df.pid.to_numpy(),
        "future_interaction": y_te,
        "y_prob": prob,
        "y_pred": pred,
    }).to_csv(OUT / "lobby1_selected_candidate_lobby2_predictions.csv", index=False)

    payload = {
        "experiment": "Lobby-1-selected candidate — held-out Lobby 2 evaluation",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "SEPARATE EXPERIMENTAL CANDIDATE — not a replacement for the "
                  "frozen Candidate B result",
        "selected_threshold": selected_label,
        "n_base_features": len(base_cols),
        "n_input_features": len(base_cols) * 3,
        "decision_threshold": DECISION_THRESHOLD,
        "seed": SEED,
        "training": {
            "sessions": len(train_ids),
            "windows": int(len(train_df)),
            "scale_pos_weight": round(float(spw), 6),
        },
        "candidate_result": new,
        "frozen_result": frozen,
        "difference": {k: round(new[k] - frozen[k], 4)
                       for k in ["positive_F1", "precision", "recall",
                                 "PR_AUC", "ROC_AUC", "tn", "fp", "fn", "tp"]},
        "lobby2_touch_number": 3,
        "frozen_artifacts_unchanged": bool(untouched),
        "sha256_before": {p.name: v for p, v in before.items()},
        "sha256_after": {p.name: v for p, v in after.items()},
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "xgboost": __import__("xgboost").__version__,
            "sklearn": __import__("sklearn").__version__,
        },
    }
    (OUT / "lobby1_selected_candidate_lobby2_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT / 'lobby1_selected_candidate_lobby2_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
