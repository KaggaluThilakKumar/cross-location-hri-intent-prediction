import os, json, time, gc, numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import KFold

ML_DIR = os.path.expanduser("~/mnt/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")
G, W, W_ROWS = "fused_refined", "0.5s", 3
SEEDS = [42, 123, 2024, 3407, 9999]
THRESHOLD = 0.4
WIN_CACHE = f"{SCRATCH}/fused_refined_0.5s_l1_window.parquet"

assert os.path.exists(WIN_CACHE), "window cache missing -- must reuse the same cached L1 window as the p=0.5 run"
win_df = pd.read_parquet(WIN_CACHE)
feat_cols = [c for c in win_df.columns if c not in ("seq_id","future_interaction")]
print(f"loaded cached L1 window: {len(win_df)} rows, {len(feat_cols)} feats")

seq_ids = np.array(sorted(win_df["seq_id"].unique()))

results_path = f"{SCRATCH}/seed_robustness_results_p04.csv"
results = pd.read_csv(results_path).to_dict("records") if os.path.exists(results_path) else []
done_seeds = set(r["seed"] for r in results)

t_start = time.time()
MAX_SECONDS = 150

for seed in SEEDS:
    if seed in done_seeds:
        print(f"seed {seed} already done, skipping")
        continue
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_f1, fold_p, fold_r = [], [], []
    for tr_idx, va_idx in kf.split(seq_ids):
        tr_seqs = set(seq_ids[tr_idx]); va_seqs = set(seq_ids[va_idx])
        tr_df = win_df[win_df["seq_id"].isin(tr_seqs)]
        va_df = win_df[win_df["seq_id"].isin(va_seqs)]
        Xtr, ytr = tr_df[feat_cols].values, tr_df["future_interaction"].values
        Xva, yva = va_df[feat_cols].values, va_df["future_interaction"].values
        n_pos, n_neg = np.sum(ytr==1), np.sum(ytr==0)
        spw = n_neg/n_pos if n_pos else 1.0
        clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, eval_metric="logloss", random_state=seed, n_jobs=2)
        clf.fit(Xtr, ytr)
        yprob = clf.predict_proba(Xva)[:,1]
        ypred = (yprob >= THRESHOLD).astype(int)
        fold_f1.append(f1_score(yva, ypred, pos_label=1, zero_division=0))
        fold_p.append(precision_score(yva, ypred, pos_label=1, zero_division=0))
        fold_r.append(recall_score(yva, ypred, pos_label=1, zero_division=0))
    results.append({"seed": seed, "threshold": THRESHOLD, "cv_mean_f1": round(float(np.mean(fold_f1)),4), "cv_std_f1": round(float(np.std(fold_f1)),4),
                     "cv_mean_precision": round(float(np.mean(fold_p)),4), "cv_mean_recall": round(float(np.mean(fold_r)),4),
                     "fold_f1": str([round(x,4) for x in fold_f1])})
    pd.DataFrame(results).to_csv(results_path, index=False)
    print(f"seed {seed}: CV mean F1={np.mean(fold_f1):.4f} +/- {np.std(fold_f1):.4f}  elapsed={time.time()-t_start:.1f}s", flush=True)
    if time.time() - t_start > MAX_SECONDS:
        print("TIME BUDGET HIT, stopping this invocation")
        raise SystemExit(0)

if len(results) == len(SEEDS):
    vals = [r["cv_mean_f1"] for r in results]
    print(f"\nACROSS {len(SEEDS)} SEEDS: mean={np.mean(vals):.4f}  std={np.std(vals):.4f}  values={vals}")
    print("ALL SEEDS DONE")
