r"""
Leakage-controlled, Lobby-1-only sweep of the orientation-pruning threshold.

WHY THIS EXISTS
---------------
The frozen configuration uses an orientation-pruning threshold of 0.6 on the
``lobby_shift`` statistic.  That value was originally chosen during an earlier
exploratory stage in which Lobby 2 *cross-location F1* had already been
examined -- a held-out test location influencing a feature-selection decision.
This script re-runs that one decision under a protocol that never looks at any
Lobby 2 label, prediction or evaluation metric, and asks a single question:

    Would 0.6 independently have been selected using Lobby 1 alone?

WHAT THIS SCRIPT DOES **NOT** CLAIM
-----------------------------------
It does not eliminate the historical selection bias.  The frozen model was
trained once, in the past, under the biased procedure; nothing run here can
undo that.  This is a *separate, new experiment* whose purpose is to measure
how much the original decision depended on having seen Lobby 2.

A SECOND, UNAVOIDABLE CAVEAT -- READ THIS
-----------------------------------------
``lobby_shift`` is defined in the project's own records as "the standardized
mean difference of each feature's distribution between Lobby 1 and Lobby 2"
(see ``phase2_feature_recovery/validate_fused_refined.py``).  The pruning
*criterion itself* is therefore computed from Lobby 2 data and cannot be made
Lobby-1-only by any re-run.

What this script controls is the *threshold value* applied to that statistic,
which is the decision that was originally made by looking at Lobby 2 F1.  The
distinction matters and is preserved throughout:

  * Original procedure  -- threshold chosen using Lobby 2 **labels and F1**.
  * This procedure      -- threshold chosen using Lobby 1 labels and F1 only;
                           the underlying statistic still uses **unlabelled
                           Lobby 2 covariates**.

That is a strictly weaker use of Lobby 2 (transductive covariate information,
no labels, no predictions, no metrics), not an absence of it.

PRE-REGISTERED SELECTION RULE (fixed before any result was inspected)
---------------------------------------------------------------------
Primary: the threshold maximising mean positive-class F1 across 5-fold
session-level cross-validation within Lobby 1, at decision probability 0.5,
with ``random_state=42`` -- i.e. exactly the historical protocol in
``historical_experiment_archive/scripts/cv_threshold_check.py``.

Secondary (robustness only, not the selector): the same sweep repeated over
five seeds, and the same folds scored at decision probability 0.4.

OUTPUTS (all new files; nothing existing is overwritten)
--------------------------------------------------------
``outputs_lobby1_pruning_sweep/``
    lobby1_pruning_sweep_folds.csv     one row per (threshold, seed, fold)
    lobby1_pruning_sweep_summary.csv   one row per (threshold, seed)
    lobby1_pruning_sweep_report.json   environment, checks, selection outcome

Usage
-----
    .\.venv\Scripts\python.exe lobby1_only_pruning_sweep.py [--stage a|b]
"""

from __future__ import annotations

import argparse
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
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import KFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_lobby1_pruning_sweep"
ARCHIVE = ROOT / "historical_experiment_archive"

CLEANED = ROOT / "outputs" / "cleaned_data.parquet"
FEATURE_SETS = ROOT / "outputs" / "feature_sets.json"
DIAGNOSTICS = ROOT / "outputs" / "feature_diagnostics_v2.csv"
RECONSTRUCTED = (ARCHIVE / "phase2_feature_recovery"
                 / "fused_refined_reconstructed.json")
CACHED_L1 = ARCHIVE / "cached_data" / "fused_refined_0.5s_l1_window.parquet"

# Frozen pipeline constants -- identical to the historical scripts.
WINDOW_ROWS = 3            # 0.5 s at 5 Hz
N_ESTIMATORS = 100
MAX_DEPTH = 6
LEARNING_RATE = 0.1
EVAL_METRIC = "logloss"
N_SPLITS = 5

# Decision probability used by the historical pruning CV (the selector).
SELECTOR_P = 0.5
# The frozen operating point, reported alongside but NOT used to select.
SECONDARY_P = 0.4

PRIMARY_SEED = 42
ALL_SEEDS = [42, 123, 2024, 3407, 9999]

# Threshold grid on lobby_shift: keep a feature when shift <= t.
# np.inf means "no orientation pruning at all" (all 384 features retained).
THRESHOLD_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, np.inf]

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> bool:
    CHECKS.append((name, bool(passed), detail))
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}"
          + (f"\n         {detail}" if detail else ""), flush=True)
    return bool(passed)


# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------
def load_feature_space():
    fs = json.loads(FEATURE_SETS.read_text())
    fused = list(fs["fused"])
    diag = pd.read_csv(DIAGNOSTICS)

    check("Original 'fused' list has 384 names", len(fused) == 384,
          f"len={len(fused)}")
    check("feature_diagnostics_v2.csv covers exactly those 384 features",
          set(diag.feature) == set(fused),
          f"diag={len(diag)}, fused={len(set(fused))}")

    shift = dict(zip(diag.feature, diag.lobby_shift.astype(float)))

    # The frozen 351 must be exactly the shift <= 0.6 subset, in fused order.
    frozen_351 = [c for c in fused if shift[c] <= 0.6]
    recon = json.loads(RECONSTRUCTED.read_text())["retained_feature_names"]
    check("shift <= 0.6 reproduces the frozen 351 feature names exactly",
          frozen_351 == list(recon),
          f"rebuilt={len(frozen_351)}, reconstructed={len(recon)}, "
          f"identical={frozen_351 == list(recon)}")

    return fused, shift, frozen_351


def columns_for(fused, shift, t):
    """Base features retained at threshold t (keep when shift <= t)."""
    return [c for c in fused if shift[c] <= t]


# ---------------------------------------------------------------------------
# Window construction -- identical arithmetic to cv_threshold_check.py
# ---------------------------------------------------------------------------
def build_l1_windows(base_cols: list[str]):
    """Build 0.5 s mean/std/delta windows for Lobby 1 over ``base_cols``.

    Built once over the full 384-feature space; every threshold is then a
    column subset, which is exactly equivalent because mean, std and delta are
    computed per column independently.
    """
    print(f"\n[build] reading {CLEANED.name} ...", flush=True)
    t0 = time.time()
    need = list(dict.fromkeys(
        base_cols + ["seq_id", "pid", "future_interaction", "source_lobby"]))
    df = pd.read_parquet(CLEANED, columns=need)
    df = df[df["source_lobby"] == "lobby_1"].copy()
    print(f"[build] Lobby 1: {len(df):,} rows  ({time.time() - t0:.1f}s)",
          flush=True)

    mean_chunks, std_chunks, delta_chunks, meta = [], [], [], []
    skipped = 0
    for (seq_id, _pid), track in df.groupby(["seq_id", "pid"], sort=False):
        if len(track) < WINDOW_ROWS:
            skipped += 1
            continue
        vals = track[base_cols].values.astype(np.float32)
        targets = track["future_interaction"].values
        sw = sliding_window_view(vals, window_shape=WINDOW_ROWS, axis=0)
        mean_chunks.append(sw.mean(axis=2))
        std_chunks.append(sw.std(axis=2))
        delta_chunks.append(sw[:, :, -1] - sw[:, :, 0])
        tail = targets[WINDOW_ROWS - 1:]
        meta.extend(zip([seq_id] * sw.shape[0], tail.astype(int)))

    arr = np.concatenate(
        [np.concatenate(mean_chunks, axis=0),
         np.concatenate(std_chunks, axis=0),
         np.concatenate(delta_chunks, axis=0)], axis=1)
    feat_cols = ([f"{c}__mean" for c in base_cols]
                 + [f"{c}__std" for c in base_cols]
                 + [f"{c}__delta" for c in base_cols])
    meta_df = pd.DataFrame(meta, columns=["seq_id", "future_interaction"])
    win = pd.concat([meta_df, pd.DataFrame(arr, columns=feat_cols)], axis=1)
    print(f"[build] windows: {win.shape[0]:,} x {len(feat_cols):,} "
          f"({time.time() - t0:.1f}s, {skipped} tracks too short)", flush=True)
    return win


def verify_against_cache(win: pd.DataFrame, frozen_351: list[str]) -> None:
    """Prove the rebuild is faithful by comparing to the cached L1 windows.

    If the rebuilt matrix matches the parquet that the frozen pipeline
    actually used, then this script's feature construction is the same
    construction -- which is what makes the sweep comparable to the frozen
    configuration at all.
    """
    if not CACHED_L1.exists():
        check("Cached Lobby 1 window parquet available for comparison", False,
              f"not found: {CACHED_L1}")
        return

    frozen_cols = ([f"{c}__mean" for c in frozen_351]
                   + [f"{c}__std" for c in frozen_351]
                   + [f"{c}__delta" for c in frozen_351])
    print(f"\n[verify] reading {CACHED_L1.name} "
          f"({CACHED_L1.stat().st_size / 1e6:.0f} MB) ...", flush=True)
    cached = pd.read_parquet(CACHED_L1)

    check("Rebuilt window count matches the cached Lobby 1 parquet",
          len(win) == len(cached), f"rebuilt={len(win):,}, cached={len(cached):,}")
    missing = [c for c in frozen_cols if c not in cached.columns]
    check("All 1,053 frozen feature columns present in the cached parquet",
          not missing, f"{len(missing)} missing")
    if missing or len(win) != len(cached):
        return

    if "future_interaction" in cached.columns:
        check("Labels identical to the cached parquet, row for row",
              bool((win["future_interaction"].to_numpy()
                    == cached["future_interaction"].to_numpy().astype(int)).all()))

    a = win[frozen_cols].to_numpy(dtype=np.float64)
    b = cached[frozen_cols].to_numpy(dtype=np.float64)
    diff = np.abs(a - b)
    mx = float(np.nanmax(diff))
    check("Rebuilt 1,053-feature matrix matches the cached parquet "
          "(max |difference| < 1e-4)", mx < 1e-4,
          f"max |diff| = {mx:.6e}, mean |diff| = {float(np.nanmean(diff)):.6e}")
    del cached, a, b, diff


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def run_cv(win: pd.DataFrame, base_cols: list[str], seed: int):
    """5-fold session-level CV within Lobby 1. Returns per-fold records."""
    feat_cols = ([f"{c}__mean" for c in base_cols]
                 + [f"{c}__std" for c in base_cols]
                 + [f"{c}__delta" for c in base_cols])
    X_all = win[feat_cols].to_numpy(dtype=np.float32)
    y_all = win["future_interaction"].to_numpy().astype(int)
    seqs_all = win["seq_id"].to_numpy()

    seq_ids = np.array(sorted(pd.unique(seqs_all)))
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

    rows = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(seq_ids), 1):
        tr_mask = np.isin(seqs_all, seq_ids[tr_idx])
        va_mask = np.isin(seqs_all, seq_ids[va_idx])
        Xtr, ytr = X_all[tr_mask], y_all[tr_mask]
        Xva, yva = X_all[va_mask], y_all[va_mask]

        n_pos, n_neg = int((ytr == 1).sum()), int((ytr == 0).sum())
        spw = (n_neg / n_pos) if n_pos else 1.0
        clf = XGBClassifier(
            n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
            learning_rate=LEARNING_RATE, scale_pos_weight=spw,
            eval_metric=EVAL_METRIC, random_state=seed, n_jobs=-1,
        )
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(Xva)[:, int(np.where(clf.classes_ == 1)[0][0])]

        rec = {
            "fold": fold,
            "n_train_sessions": int(len(tr_idx)),
            "n_val_sessions": int(len(va_idx)),
            "n_train_windows": int(tr_mask.sum()),
            "n_val_windows": int(va_mask.sum()),
            "n_val_positive": int((yva == 1).sum()),
            "scale_pos_weight": round(float(spw), 6),
        }
        for tag, p in (("p05", SELECTOR_P), ("p04", SECONDARY_P)):
            pred = (prob >= p).astype(int)
            rec[f"f1_{tag}"] = float(f1_score(yva, pred, zero_division=0))
            rec[f"precision_{tag}"] = float(
                precision_score(yva, pred, zero_division=0))
            rec[f"recall_{tag}"] = float(recall_score(yva, pred, zero_division=0))
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "b"], default="b",
                    help="a = primary seed only; b = all five seeds")
    args = ap.parse_args()
    seeds = [PRIMARY_SEED] if args.stage == "a" else ALL_SEEDS

    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 74)
    print("LOBBY-1-ONLY ORIENTATION-PRUNING THRESHOLD SWEEP")
    print("=" * 74)
    print("No Lobby 2 label, prediction or evaluation metric is read by this "
          "script.\nThe lobby_shift statistic it thresholds is itself a "
          "Lobby-1-vs-Lobby-2\ndistribution comparison -- see the module "
          "docstring.\n")

    print("[1] Feature space")
    fused, shift, frozen_351 = load_feature_space()

    grid = []
    seen = set()
    for t in THRESHOLD_GRID:
        cols = columns_for(fused, shift, t)
        key = tuple(cols)
        label = "inf (no pruning)" if np.isinf(t) else f"{t:.1f}"
        if key in seen:
            print(f"      threshold {label}: {len(cols)} features "
                  f"(duplicate feature set, skipped)")
            continue
        seen.add(key)
        grid.append((t, label, cols))
        print(f"      threshold {label:>16}: {len(cols):3d} features retained")

    print("\n[2] Building Lobby 1 windows over the full 384-feature space")
    win = build_l1_windows(fused)

    print("\n[3] Faithfulness check against the cached frozen windows")
    verify_against_cache(win, frozen_351)

    if any(not ok for _, ok, _ in CHECKS):
        print("\nERROR: a structural check failed. Refusing to run the sweep, "
              "because its results would not be comparable to the frozen "
              "configuration.")
        return 1

    print(f"\n[4] Cross-validation: {len(grid)} thresholds x {len(seeds)} seeds "
          f"x {N_SPLITS} folds = {len(grid) * len(seeds) * N_SPLITS} fits")
    fold_rows, summary_rows = [], []
    t_start = time.time()
    for t, label, cols in grid:
        for seed in seeds:
            t0 = time.time()
            recs = run_cv(win, cols, seed)
            for r in recs:
                r.update({"threshold": label, "threshold_value": float(t),
                          "n_base_features": len(cols),
                          "n_input_features": len(cols) * 3, "seed": seed})
                fold_rows.append(r)
            f1_05 = [r["f1_p05"] for r in recs]
            f1_04 = [r["f1_p04"] for r in recs]
            summary_rows.append({
                "threshold": label,
                "threshold_value": float(t),
                "n_base_features": len(cols),
                "n_input_features": len(cols) * 3,
                "seed": seed,
                "cv_mean_f1_p05": round(float(np.mean(f1_05)), 4),
                "cv_std_f1_p05": round(float(np.std(f1_05)), 4),
                "cv_mean_f1_p04": round(float(np.mean(f1_04)), 4),
                "cv_std_f1_p04": round(float(np.std(f1_04)), 4),
                "cv_mean_precision_p05": round(
                    float(np.mean([r["precision_p05"] for r in recs])), 4),
                "cv_mean_recall_p05": round(
                    float(np.mean([r["recall_p05"] for r in recs])), 4),
                "fold_f1_p05": [round(x, 4) for x in f1_05],
            })
            print(f"    t={label:>16} seed={seed:<5} "
                  f"CV F1@0.5 = {np.mean(f1_05):.4f} +/- {np.std(f1_05):.4f}   "
                  f"(CV F1@0.4 = {np.mean(f1_04):.4f})   "
                  f"[{time.time() - t0:.0f}s]", flush=True)
            pd.DataFrame(fold_rows).to_csv(
                OUT / "lobby1_pruning_sweep_folds.csv", index=False)
            pd.DataFrame(summary_rows).to_csv(
                OUT / "lobby1_pruning_sweep_summary.csv", index=False)

    elapsed = time.time() - t_start
    summary = pd.DataFrame(summary_rows)

    # ---- pre-registered primary selection --------------------------------
    print("\n[5] Pre-registered selection "
          "(max CV mean F1 @ p=0.5, seed 42)")
    primary = summary[summary.seed == PRIMARY_SEED].copy()
    primary = primary.sort_values("cv_mean_f1_p05", ascending=False)
    selected = primary.iloc[0]
    print(primary[["threshold", "n_base_features", "cv_mean_f1_p05",
                   "cv_std_f1_p05"]].to_string(index=False))
    print(f"\n    SELECTED: threshold {selected.threshold} "
          f"({int(selected.n_base_features)} features), "
          f"CV mean F1 = {selected.cv_mean_f1_p05:.4f}")

    frozen_row = primary[primary.threshold == "0.6"]
    frozen_f1 = float(frozen_row.cv_mean_f1_p05.iloc[0]) if len(frozen_row) else None
    gap = (float(selected.cv_mean_f1_p05) - frozen_f1) if frozen_f1 is not None else None
    reselected = str(selected.threshold) == "0.6"
    print(f"    Threshold 0.6 CV mean F1 = {frozen_f1:.4f}"
          if frozen_f1 is not None else "    Threshold 0.6 not in grid")
    print(f"    Would 0.6 have been selected on Lobby 1 alone? "
          f"{'YES' if reselected else 'NO'}")
    if gap is not None and not reselected:
        print(f"    Gap to the selected threshold: {gap:.4f} F1")

    # ---- multi-seed stability -------------------------------------------
    across = None
    if len(seeds) > 1:
        print("\n[6] Across-seed means (robustness, not the selector)")
        across = (summary.groupby(["threshold", "threshold_value",
                                   "n_base_features"], as_index=False)
                  .agg(mean_f1_p05=("cv_mean_f1_p05", "mean"),
                       std_across_seeds=("cv_mean_f1_p05", "std"),
                       mean_f1_p04=("cv_mean_f1_p04", "mean"))
                  .sort_values("mean_f1_p05", ascending=False))
        across["mean_f1_p05"] = across.mean_f1_p05.round(4)
        across["std_across_seeds"] = across.std_across_seeds.round(4)
        across["mean_f1_p04"] = across.mean_f1_p04.round(4)
        print(across.to_string(index=False))
        across.to_csv(OUT / "lobby1_pruning_sweep_across_seeds.csv", index=False)

    report = {
        "experiment": "Lobby-1-only orientation-pruning threshold sweep",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "relationship_to_frozen_result": (
            "This is a NEW, separate experiment. It does not modify, replace "
            "or re-validate the frozen Candidate B model, its predictions, its "
            "configuration or its reported Lobby 2 results, and it does not "
            "eliminate the historical selection bias -- the frozen model was "
            "trained under the original, Lobby-2-informed procedure."
        ),
        "lobby2_usage_disclosure": (
            "No Lobby 2 label, prediction or evaluation metric was read during "
            "threshold selection. However, the lobby_shift statistic being "
            "thresholded is itself defined as the standardized mean difference "
            "of each feature's distribution between Lobby 1 and Lobby 2, so "
            "the pruning CRITERION uses unlabelled Lobby 2 covariates by "
            "construction and cannot be made Lobby-1-only. What is controlled "
            "here is the THRESHOLD VALUE, which is the decision that was "
            "originally made by inspecting Lobby 2 F1."
        ),
        "pre_registered_selection_rule": (
            "Maximum mean positive-class F1 across 5-fold session-level "
            "cross-validation within Lobby 1, decision probability 0.5, "
            "random_state=42 -- identical to the historical protocol in "
            "historical_experiment_archive/scripts/cv_threshold_check.py."
        ),
        "protocol": {
            "data": "Lobby 1 only, from outputs/cleaned_data.parquet",
            "split": "KFold(n_splits=5, shuffle=True, random_state=seed) over "
                     "sorted unique seq_id -- session level, never row level",
            "window_rows": WINDOW_ROWS,
            "window_seconds": 0.5,
            "temporal_representation": "mean + std + delta",
            "classifier": "XGBClassifier",
            "hyperparameters": {
                "n_estimators": N_ESTIMATORS, "max_depth": MAX_DEPTH,
                "learning_rate": LEARNING_RATE, "eval_metric": EVAL_METRIC,
                "scale_pos_weight": "n_neg/n_pos on each training fold",
            },
            "selector_decision_probability": SELECTOR_P,
            "secondary_decision_probability": SECONDARY_P,
            "seeds": seeds,
            "thresholds_tested": [lbl for _, lbl, _ in grid],
            "n_fits": len(grid) * len(seeds) * N_SPLITS,
            "wall_clock_seconds": round(elapsed, 1),
        },
        "structural_checks": [
            {"check": n, "passed": ok, "detail": d} for n, ok, d in CHECKS
        ],
        "result": {
            "selected_threshold": str(selected.threshold),
            "selected_n_base_features": int(selected.n_base_features),
            "selected_cv_mean_f1_p05": float(selected.cv_mean_f1_p05),
            "frozen_threshold_0.6_cv_mean_f1_p05": frozen_f1,
            "frozen_0.6_independently_reselected": bool(reselected),
            "f1_gap_selected_minus_0.6": (round(gap, 4) if gap is not None else None),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xgboost": __import__("xgboost").__version__,
            "sklearn": __import__("sklearn").__version__,
        },
    }
    if across is not None:
        report["across_seed_ranking"] = across.to_dict("records")

    (OUT / "lobby1_pruning_sweep_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}")
    print(f"Total wall clock: {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
