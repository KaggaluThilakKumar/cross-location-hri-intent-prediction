import os, json, time, numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from xgboost import XGBClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

ML_DIR = os.path.expanduser("~/mnt/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")

with open(f"{ML_DIR}/outputs/splits.json") as f:
    splits = json.load(f)
with open(f"{ML_DIR}/outputs/feature_sets.json") as f:
    fs = json.load(f)

df_full = pd.read_parquet(f"{ML_DIR}/outputs/cleaned_data.parquet")
df_l1 = df_full[df_full["source_lobby"] == "lobby_1"].copy()
del df_full
w_rows = 3  # 0.5s

def build_window_l1(cols):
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

results_path = f"{SCRATCH}/cv_threshold_results.csv"
results = pd.read_csv(results_path).to_dict("records") if os.path.exists(results_path) else []
done = set(r["threshold"] for r in results)

for thr_name in ["fused_t0.0", "fused_t0.4", "fused_t0.8"]:
    if thr_name in done:
        continue
    cols = fs[thr_name]
    win_df, feat_cols = build_window_l1(cols)
    seq_ids = np.array(sorted(win_df["seq_id"].unique()))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_f1 = []
    for tr_idx, va_idx in kf.split(seq_ids):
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
        ypred = (yprob >= 0.5).astype(int)
        fold_f1.append(f1_score(yva, ypred, pos_label=1, zero_division=0))
    results.append({"threshold": thr_name, "n_features": len(cols), "cv_mean_f1": round(float(np.mean(fold_f1)),4),
                     "cv_std_f1": round(float(np.std(fold_f1)),4), "fold_f1": [round(x,4) for x in fold_f1]})
    pd.DataFrame(results).to_csv(results_path, index=False)
    print(f"{thr_name} ({len(cols)} feat): CV mean F1={np.mean(fold_f1):.4f} +/- {np.std(fold_f1):.4f}", flush=True)

print("DONE")
