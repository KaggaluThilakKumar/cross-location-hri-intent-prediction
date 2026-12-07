import os, json, time, gc, joblib, numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_curve, auc, roc_auc_score, confusion_matrix

SCRATCH = os.path.expanduser("~/scratch_ml")
ML_DIR = os.path.expanduser("~/mnt/ML")
with open(f"{SCRATCH}/splits.json") as f:
    splits = json.load(f)
train_seq_ids = set(str(s) for s in splits["train_seq_ids"])
val_seq_ids = set(str(s) for s in splits["val_seq_ids"])
test_seq_ids = set(str(s) for s in splits["test_seq_ids"])

G, W, W_ROWS = "fused_refined", "0.5s", 3

with open(f"{ML_DIR}/outputs/feature_sets.json") as f:
    fs = json.load(f)
cols = fs[G]
needed = list(dict.fromkeys(["seq_id","pid","source_lobby","future_interaction"] + cols))

t0 = time.time()
df = pd.read_parquet(f"{ML_DIR}/outputs/cleaned_data.parquet", columns=needed)
for c in cols:
    df[c] = df[c].astype(np.float32)
print(f"loaded {len(df)} rows x {len(needed)} cols in {time.time()-t0:.1f}s", flush=True)

mean_chunks, std_chunks, meta_records = [], [], []
n_tracks = 0
for (seq_id, pid), track_df in df.groupby(["seq_id", "pid"], sort=False):
    n_rows = len(track_df)
    if n_rows < W_ROWS:
        continue
    vals = track_df[cols].values
    targets = track_df["future_interaction"].values
    lobby = track_df["source_lobby"].values[0]
    sw = sliding_window_view(vals, window_shape=W_ROWS, axis=0)
    mean_chunks.append(sw.mean(axis=2).astype(np.float32))
    std_chunks.append(sw.std(axis=2).astype(np.float32))
    n_win = sw.shape[0]
    tail = targets[W_ROWS-1:]
    meta_records.extend(zip([seq_id]*n_win,[pid]*n_win,[lobby]*n_win,tail.astype(int)))
    n_tracks += 1
del df
gc.collect()
print(f"processed {n_tracks} tracks in {time.time()-t0:.1f}s", flush=True)

mean_arr = np.concatenate(mean_chunks, axis=0); del mean_chunks
std_arr = np.concatenate(std_chunks, axis=0); del std_chunks
full_arr = np.concatenate([mean_arr, std_arr], axis=1); del mean_arr, std_arr
gc.collect()
meta_df = pd.DataFrame(meta_records, columns=["seq_id","pid","source_lobby","future_interaction"]); del meta_records
colnames = [f"{c}__mean" for c in cols]+[f"{c}__std" for c in cols]
feat_df = pd.DataFrame(full_arr, columns=colnames); del full_arr
win_df = pd.concat([meta_df, feat_df], axis=1)
win_df["seq_id"] = win_df["seq_id"].astype(str)
print(f"mean+std window built: {len(win_df)} rows, {len(colnames)} features, {time.time()-t0:.1f}s", flush=True)

feat_cols = colnames
train_df = win_df[win_df["seq_id"].isin(train_seq_ids)]
val_df = win_df[win_df["seq_id"].isin(val_seq_ids)]
test_df = win_df[win_df["seq_id"].isin(test_seq_ids)]
X_train, y_train = train_df[feat_cols].values, train_df["future_interaction"].values
X_val, y_val = val_df[feat_cols].values, val_df["future_interaction"].values
X_test, y_test = test_df[feat_cols].values, test_df["future_interaction"].values
del win_df, train_df, val_df, test_df
gc.collect()
n_pos, n_neg = np.sum(y_train==1), np.sum(y_train==0)
spw = n_neg/n_pos if n_pos else 1.0
print(f"train {X_train.shape} val {X_val.shape} test {X_test.shape}  {time.time()-t0:.1f}s", flush=True)

clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=2)
clf.fit(X_train, y_train)
joblib.dump({"model": clf, "feature_cols": feat_cols}, f"{SCRATCH}/mean_std_only_fused_0.5s_XGBoost.joblib")
print(f"model trained {time.time()-t0:.1f}s", flush=True)

def full_metrics(y_true, y_pred, y_prob):
    pos_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    p_curve, r_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(r_curve, p_curve)
    roc_auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    return dict(positive_F1=round(pos_f1,4), precision=round(prec,4), recall=round(rec,4),
                PR_AUC=round(pr_auc,4), ROC_AUC=round(roc_auc,4), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

rows = []
for split_name, Xs, ys in [("within_location_val", X_val, y_val), ("cross_location_test", X_test, y_test)]:
    y_prob = clf.predict_proba(Xs)[:,1]
    y_pred = (y_prob >= 0.5).astype(int)
    m = full_metrics(ys, y_pred, y_prob)
    m.update(temporal_rep="mean_std", split=split_name, n_samples=len(ys), positive_count=int(ys.sum()))
    rows.append(m)
    print(split_name, m, flush=True)

pd.DataFrame(rows).to_csv(f"{ML_DIR}/outputs/mean_std_ablation_results.csv", index=False)
print("DONE")
