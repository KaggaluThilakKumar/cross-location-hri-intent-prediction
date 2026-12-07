import os, json, time, numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

ML_DIR = os.path.expanduser("~/mnt/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")
WINDOW_ROWS = {"0.5s": 3, "1.0s": 5, "2.0s": 10, "3.0s": 15, "4.0s": 20}

with open(f"{ML_DIR}/outputs/splits.json") as f:
    splits = json.load(f)
lobby1_seq_ids = sorted(set(str(s) for s in splits["train_seq_ids"]) | set(str(s) for s in splits["val_seq_ids"]))
print(f"Lobby-1 sessions available for CV: {len(lobby1_seq_ids)} (Lobby 2 NOT loaded at all in this script)")

with open(f"{ML_DIR}/outputs/feature_sets.json") as f:
    fs = json.load(f)

df_full = pd.read_parquet(f"{ML_DIR}/outputs/cleaned_data.parquet")
df_l1 = df_full[df_full["source_lobby"] == "lobby_1"].copy()   # Lobby 1 ONLY, by construction
del df_full
print("Lobby-1 rows:", len(df_l1), "-- confirms no lobby_2 rows present:", (df_l1['source_lobby']=='lobby_2').sum())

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

CANDIDATES = [
    ("relative_refined","3.0s","LogisticRegression"),
    ("relative_refined","2.0s","LogisticRegression"),
    ("relative_refined","4.0s","LogisticRegression"),
    ("fused_refined","0.5s","XGBoost"),
    ("fused_refined","1.0s","XGBoost"),
    ("relative_refined","1.0s","LogisticRegression"),
    ("relative_refined","2.0s","RandomForest"),
    ("fused_refined","3.0s","RandomForest"),
    ("fused_refined","4.0s","LogisticRegression"),
    ("fused_refined","2.0s","XGBoost"),
    ("relative_refined","1.0s","XGBoost"),
    ("fused_refined","3.0s","LogisticRegression"),
]

results_path = f"{SCRATCH}/cv_lobby1_results.csv"
results = pd.read_csv(results_path).to_dict("records") if os.path.exists(results_path) else []
done = set((r["feature_group"], r["window"], r["classifier"]) for r in results)

window_cache = {}
t_start = time.time()
MAX_SECONDS = 90

for g, w, c_name in CANDIDATES:
    if (g,w,c_name) in done:
        continue
    key = (g,w)
    if key not in window_cache:
        win_df, feat_cols = build_window_l1(g, w)
        window_cache[key] = (win_df, feat_cols)
    win_df, feat_cols = window_cache[key]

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
        if c_name == "RandomForest":
            clf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_split=5, class_weight="balanced", random_state=42, n_jobs=-1)
        elif c_name == "LogisticRegression":
            clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42))
        else:
            clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1)
        clf.fit(Xtr, ytr)
        yprob = clf.predict_proba(Xva)[:,1]
        ypred = (yprob >= 0.5).astype(int)
        fold_f1.append(f1_score(yva, ypred, pos_label=1, zero_division=0))
    results.append({"feature_group": g, "window": w, "classifier": c_name,
                     "cv_mean_f1": round(float(np.mean(fold_f1)),4), "cv_std_f1": round(float(np.std(fold_f1)),4),
                     "fold_f1": [round(x,4) for x in fold_f1]})
    pd.DataFrame(results).to_csv(results_path, index=False)
    print(f"{g} {w} {c_name}: CV mean F1={np.mean(fold_f1):.4f} +/- {np.std(fold_f1):.4f}  folds={[round(x,3) for x in fold_f1]}", flush=True)
    if time.time() - t_start > MAX_SECONDS:
        print("TIME BUDGET HIT")
        raise SystemExit(0)

print("CV SWEEP DONE")
