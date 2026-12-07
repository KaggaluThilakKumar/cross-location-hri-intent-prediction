"""
run_frozen_evaluation.py
Phase 3 — reproducible evaluation of the frozen October 5 Lobby-2 result.

Deliberately simple (undergraduate-project scope): one script, one pass, read-only on
every original artifact. It does NOT train, tune, or touch the original prediction file.

Steps (matches the Phase 3 task spec exactly):
  1. Load the Phase 2 reconstructed feature configuration.
  2. Load the cached Lobby-2 test data (historical_experiment_archive/cached_data/).
  3. Validate expected feature names + ordering against Candidate B's own stored list.
  4. Prepare the 1,053-dim input.
  5. Load Candidate B (NOT Candidate A).
  6. Generate predictions.
  7. Apply the frozen 0.4 threshold.
  8. Compute F1 / precision / recall / PR-AUC / ROC-AUC.
  9. Compute the confusion matrix.
 10. Save results + predictions to a new, separate output folder.

Then compares every computed number against the expected frozen values and reports
exact differences -- it does not silently accept or force a match.
"""

import os
import sys
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    precision_recall_curve, auc, roc_auc_score, confusion_matrix,
)

ML_DIR = os.environ.get("ML_DIR", os.path.expanduser("~/mnt/Desktop/ML"))
ARCHIVE_DIR = os.path.join(ML_DIR, "historical_experiment_archive")
OUT_DIR = os.path.join(ARCHIVE_DIR, "phase3_frozen_evaluation")
os.makedirs(OUT_DIR, exist_ok=True)

RECONSTRUCTED_CONFIG_PATH = os.path.join(ARCHIVE_DIR, "phase2_feature_recovery", "fused_refined_reconstructed.json")
LOBBY2_CACHE_PATH = os.path.join(ARCHIVE_DIR, "cached_data", "lobby2_test_fused_refined_0.5s.parquet")
CANDIDATE_B_PATH = os.path.join(ML_DIR, "outputs", "models_full45", "fused_refined_0.5s_XGBoost.joblib")
FROZEN_CONFIG_PATH = os.path.join(ML_DIR, "outputs", "final_frozen_config.json")
LIVE_PREDICTIONS_PATH = os.path.join(ML_DIR, "outputs", "lobby2_test_predictions.csv")  # read-only reference, never written to

THRESHOLD = 0.4

EXPECTED = {
    "F1": 0.3371, "precision": 0.3135, "recall": 0.3645,
    "PR_AUC": 0.2890, "ROC_AUC": 0.8801,
    "TN": 50252, "FP": 2126, "FN": 1693, "TP": 971,
}


def log(msg):
    print(msg)


def main():
    t0 = time.time()
    run_log = {"steps": []}

    def step(name, ok, detail=""):
        status = "OK" if ok else "FAIL"
        run_log["steps"].append({"step": name, "status": status, "detail": detail})
        log(f"[{status}] {name}  {detail}")
        if not ok:
            raise RuntimeError(f"Step failed: {name} -- {detail}")

    # --- Environment record ---
    env = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "ML_DIR": ML_DIR,
    }
    log("=== ENVIRONMENT ===")
    log(json.dumps(env, indent=2))
    run_log["environment"] = env

    # --- Step 1: load frozen config + Phase 2 reconstructed feature list ---
    with open(FROZEN_CONFIG_PATH) as f:
        frozen_cfg = json.load(f)
    with open(RECONSTRUCTED_CONFIG_PATH) as f:
        recon_cfg = json.load(f)
    base_features = recon_cfg["retained_feature_names"]
    step("Load frozen_config.json and Phase 2 reconstructed feature list",
         len(base_features) == 351, f"base_features={len(base_features)}")

    expected_feat_cols = (
        [f"{c}__mean" for c in base_features]
        + [f"{c}__std" for c in base_features]
        + [f"{c}__delta" for c in base_features]
    )
    step("Built expected 1053-column list (351 mean + 351 std + 351 delta, in Phase-2 order)",
         len(expected_feat_cols) == 1053)

    # --- Step 2: load cached Lobby-2 test data ---
    if not os.path.exists(LOBBY2_CACHE_PATH):
        step("Load Lobby-2 cached parquet", False, f"NOT FOUND at {LOBBY2_CACHE_PATH}")
    win_df = pd.read_parquet(LOBBY2_CACHE_PATH)
    step("Load Lobby-2 cached parquet", True, f"shape={win_df.shape}, path={LOBBY2_CACHE_PATH}")

    # --- Step 3: load Candidate B and validate feature names + ORDER ---
    candB = joblib.load(CANDIDATE_B_PATH)
    clf = candB["model"]
    candB_feat_cols = candB["feature_cols"]
    step("Load Candidate B (outputs/models_full45/fused_refined_0.5s_XGBoost.joblib)",
         True, f"feature_group={candB.get('feature_group')!r}, n_feat_cols={len(candB_feat_cols)}")

    order_match = (candB_feat_cols == expected_feat_cols)
    if not order_match:
        first_diff = next((i for i, (a, b) in enumerate(zip(candB_feat_cols, expected_feat_cols)) if a != b), None)
        detail = f"first_diff_index={first_diff}" if first_diff is not None else "length mismatch"
    else:
        detail = "exact match, all 1053 names and order"
    step("Candidate B's own stored feature_cols match the Phase-2-reconstructed 1053-column list EXACTLY",
         order_match, detail)

    missing_in_parquet = [c for c in candB_feat_cols if c not in win_df.columns]
    step("All 1053 required columns are present in the cached Lobby-2 parquet",
         len(missing_in_parquet) == 0, f"missing={missing_in_parquet}")

    required_meta = ["seq_id", "pid", "future_interaction"]
    missing_meta = [c for c in required_meta if c not in win_df.columns]
    step("Required metadata columns present (seq_id, pid, future_interaction)",
         len(missing_meta) == 0, f"missing={missing_meta}")

    # --- Step 4: prepare the 1053-dim input, using the MODEL's own stored column order (safest) ---
    X_test = win_df[candB_feat_cols].values
    y_test = win_df["future_interaction"].values
    step("Prepared X_test / y_test", X_test.shape[1] == 1053, f"X_test.shape={X_test.shape}")

    # --- Step 5/6: predict (Candidate B only -- Candidate A is never loaded in this script) ---
    y_prob = clf.predict_proba(X_test)[:, 1]
    step("Generated predictions with Candidate B", True, f"n_predictions={len(y_prob)}")

    # --- Step 7: apply frozen threshold ---
    y_pred = (y_prob >= THRESHOLD).astype(int)
    step(f"Applied frozen classification threshold ({THRESHOLD})", True)

    # --- Step 8: metrics ---
    f1 = round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4)
    prec = round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4)
    rec = round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4)
    p_curve, r_curve, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = round(float(auc(r_curve, p_curve)), 4)
    roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)
    step("Computed F1 / precision / recall / PR-AUC / ROC-AUC", True,
         f"F1={f1}, precision={prec}, recall={rec}, PR_AUC={pr_auc}, ROC_AUC={roc_auc}")

    # --- Step 9: confusion matrix ---
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    step("Computed confusion matrix", True, f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    computed = {"F1": f1, "precision": prec, "recall": rec, "PR_AUC": pr_auc, "ROC_AUC": roc_auc,
                "TN": tn, "FP": fp, "FN": fn, "TP": tp}

    # --- Compare against expected frozen values (never force a match) ---
    diffs = {k: round(computed[k] - EXPECTED[k], 6) for k in EXPECTED}
    all_exact = all(computed[k] == EXPECTED[k] for k in EXPECTED)
    step("Compared computed metrics against the expected frozen values", True,
         f"all_exact_match={all_exact}, diffs={diffs}")

    # --- Also diff the actual probabilities against the live saved predictions file, read-only ---
    max_abs_prob_diff = None
    if os.path.exists(LIVE_PREDICTIONS_PATH):
        live_df = pd.read_csv(LIVE_PREDICTIONS_PATH)
        same_order = (
            len(live_df) == len(win_df)
            and (live_df["seq_id"].astype(str).values == win_df["seq_id"].astype(str).values).all()
            and (live_df["pid"].astype(str).values == win_df["pid"].astype(str).values).all()
        )
        if same_order:
            max_abs_prob_diff = float(np.max(np.abs(live_df["y_prob"].values - y_prob)))
        step("Compared reproduced probabilities against the live outputs/lobby2_test_predictions.csv (read-only)",
             True, f"row_order_aligned={same_order}, max_abs_prob_diff={max_abs_prob_diff}")

    # --- Step 10: save outputs to a NEW, separate folder (never touches the original file) ---
    out_predictions_path = os.path.join(OUT_DIR, "run_frozen_evaluation_predictions.csv")
    out_df = win_df[["seq_id", "pid", "future_interaction"]].copy()
    out_df["y_prob"] = y_prob
    out_df["y_pred"] = y_pred
    out_df.to_csv(out_predictions_path, index=False)

    out_results = {
        "computed_metrics": computed,
        "expected_frozen_metrics": EXPECTED,
        "exact_differences": diffs,
        "all_exact_match": all_exact,
        "max_abs_prob_diff_vs_live_predictions_csv": max_abs_prob_diff,
        "threshold_used": THRESHOLD,
        "n_rows": int(len(win_df)),
        "n_positive": int(y_test.sum()),
        "environment": env,
        "run_log": run_log["steps"],
        "candidate_used": "Candidate B (outputs/models_full45/fused_refined_0.5s_XGBoost.joblib) -- Candidate A never loaded",
    }
    out_results_path = os.path.join(OUT_DIR, "run_frozen_evaluation_results.json")
    with open(out_results_path, "w") as f:
        json.dump(out_results, f, indent=2, default=str)

    log("\n" + "=" * 70)
    log(f"DONE in {time.time()-t0:.1f}s")
    log(f"Predictions saved to: {out_predictions_path}")
    log(f"Results saved to:     {out_results_path}")
    log(f"ALL EXACT MATCH: {all_exact}")
    log("=" * 70)


if __name__ == "__main__":
    main()
