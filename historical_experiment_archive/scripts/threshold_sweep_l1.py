import os, json, time, numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import KFold

ML_DIR = os.path.expanduser("~/mnt/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")
WINDOW_ROWS = {"0.5s": 3}
GROUP, WIN, CLF = "fused_refined", "0.5s", "XGBoost"
THRESHOLDS = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]

with open(f"{ML_DIR}/outputs/splits.json") as f:
    splits = json.load(f)
lobby1_seq_ids = sorted(set(str(s) for s in splits["train_seq_ids"]) | set(str(s) for s in splits["val_seq_ids"]))
print(f"Lobby-1 sessions for CV: {len(lobby1_seq_ids)} (Lobby 2 NOT loaded)")

with open(f"{ML_DIR}/outputs/feature_sets.json") as f:
    fs = json.load(f)

df_full = pd.read_parquet(f"{ML_DIR}/outputs/cleaned_data.parquet")
df_l1 = df_full[df_full["source_lobby"] == "lobby_1"].copy()
del df_full
print("Lobby-1 rows:", len(df_l1), "-- lobby_2 rows present:", (df_l1['source_lobby']=='lobby_2').sum())

def build_window_l1(group, w_name):
    cols = fs[group]
    w_rows = WINDOW_ROWS[w_name]
    grouped = list(df_l1.groupby(["seq_id","pid"], sort=False))
    mean_chunks, std_chunks, delta_chunks, meta = [], [], [], []
    for (seq_id, pid), track_df in grouped:
        n_rows = len(track_df)
        if n_rows < w_rows: continue
        vals = track_df[cols].values.astype(np.float32)
        targets = track_df["future_interaction"].values
        sw = sliding_window_view(vals, window_shape=w_rows, axis=0)
        mean_chunks.append(sw.mean(axis=2)); std_chunks.append(sw.std(axis=2)); delta_chunks.append(sw[:,:,-1]-sw[:,:,0])
        n_win = sw.shape[0]
        tail = targets[w_rows-1:]
        meta.extend(zip([seq_id]*n_win, tail.astype(int)))
    full_arr = np.concatenate([np.concatenate(mean_chunks,axis=0), np.concatenate(std_chunks,axis=0), np.concatenate(delta_chunks,axis=0)], axis=1)
    meta_df = pd.DataFrame(meta, columns=["seq_id","future_interaction"])
    feat_cols = [f"{c}__mean" for c in cols]+[f"{c}__std" for c in cols]+[f"{c}__delta" for c in cols]
    feat_df = pd.DataFrame(full_arr, columns=feat_cols)
    return pd.concat([meta_df, feat_df], axis=1), feat_cols

print("Building window (fused_refined, 0.5s)...")
t0 = time.time()
win_df, feat_cols = build_window_l1(GROUP, WIN)
print(f"Window built: {len(win_df)} rows, {len(feat_cols)} features, {time.time()-t0:.1f}s")

seq_ids = np.array(sorted(win_df["seq_id"].unique()))
kf = KFold(n_splits=5, shuffle=True, random_state=42)  # SAME split as cv_lobby1_results.csv for consistency

fold_results = []  # per fold, per threshold
for fold_i, (tr_idx, va_idx) in enumerate(kf.split(seq_ids)):
    tr_seqs = set(seq_ids[tr_idx]); va_seqs = set(seq_ids[va_idx])
    tr_df = win_df[win_df["seq_id"].isin(tr_seqs)]
    va_df = win_df[win_df["seq_id"].isin(va_seqs)]
    Xtr, ytr = tr_df[feat_cols].values, tr_df["future_interaction"].values
    Xva, yva = va_df[feat_cols].values, va_df["future_interaction"].values
    n_pos, n_neg = np.sum(ytr==1), np.sum(ytr==0)
    spw = n_neg/n_pos if n_pos else 1.0
    clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)
    yprob = clf.predict_proba(Xva)[:,1]
    for thr in THRESHOLDS:
        ypred = (yprob >= thr).astype(int)
        p = precision_score(yva, ypred, pos_label=1, zero_division=0)
        r = recall_score(yva, ypred, pos_label=1, zero_division=0)
        f1 = f1_score(yva, ypred, pos_label=1, zero_division=0)
        fold_results.append({"fold": fold_i, "threshold": thr, "precision": p, "recall": r, "f1": f1})
    print(f"fold {fold_i} done, {time.time()-t0:.1f}s elapsed", flush=True)

df_fold = pd.DataFrame(fold_results)
df_fold.to_csv(f"{SCRATCH}/threshold_sweep_folds.csv", index=False)

summary = df_fold.groupby("threshold").agg(
    mean_f1=("f1","mean"), std_f1=("f1","std"),
    mean_precision=("precision","mean"), mean_recall=("recall","mean")
).reset_index().sort_values("threshold")
summary.to_csv(f"{SCRATCH}/threshold_sweep_summary.csv", index=False)
print(summary.to_string(index=False))

best = summary.loc[summary["mean_f1"].idxmax()]
print(f"\nSELECTED THRESHOLD (max mean CV F1, Lobby-1 only): {best['threshold']}  mean_f1={best['mean_f1']:.4f}  precision={best['mean_precision']:.4f}  recall={best['mean_recall']:.4f}")
with open(f"{SCRATCH}/selected_threshold.json","w") as f:
    json.dump({"selected_threshold": float(best["threshold"]), "cv_mean_f1": float(best["mean_f1"]),
                "cv_mean_precision": float(best["mean_precision"]), "cv_mean_recall": float(best["mean_recall"]),
                "selection_rule": "max mean positive-class F1 across 5-fold Lobby-1-only CV, fused_refined/0.5s/XGBoost"}, f, indent=2)
print("DONE")
