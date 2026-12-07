import os, json, time, joblib, numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_curve, auc, roc_auc_score, confusion_matrix

SCRATCH = os.path.expanduser("~/scratch_ml")
ML_DIR = os.path.expanduser("~/mnt/ML")
with open(f"{SCRATCH}/splits.json") as f:
    splits = json.load(f)
train_seq_ids = set(str(s) for s in splits["train_seq_ids"])
val_seq_ids = set(str(s) for s in splits["val_seq_ids"])
test_seq_ids = set(str(s) for s in splits["test_seq_ids"])

GROUPS = ["skeleton_refined", "relative_refined", "fused_refined"]
WINDOWS = ["0.5s", "1.0s", "2.0s", "3.0s", "4.0s"]
WINDOW_ROWS = {"0.5s": 3, "1.0s": 5, "2.0s": 10, "3.0s": 15, "4.0s": 20}
CLASSIFIERS = ["RandomForest", "LogisticRegression", "XGBoost"]

def build_window(g, w):
    with open(f"{ML_DIR}/outputs/feature_sets.json") as f:
        fs = json.load(f)
    cols = fs[g]
    df = pd.read_parquet(f"{ML_DIR}/outputs/cleaned_data.parquet")
    grouped = list(df.groupby(["seq_id", "pid"], sort=False))
    w_rows = WINDOW_ROWS[w]
    mean_chunks, std_chunks, delta_chunks, meta_records = [], [], [], []
    for (seq_id, pid), track_df in grouped:
        n_rows = len(track_df)
        if n_rows < w_rows:
            continue
        vals = track_df[cols].values.astype(np.float32)
        targets = track_df["future_interaction"].values
        lobby = track_df["source_lobby"].values[0]
        sw = sliding_window_view(vals, window_shape=w_rows, axis=0)
        mean_chunks.append(sw.mean(axis=2)); std_chunks.append(sw.std(axis=2)); delta_chunks.append(sw[:,:,-1]-sw[:,:,0])
        n_win = sw.shape[0]
        tail = targets[w_rows-1:]
        meta_records.extend(zip([seq_id]*n_win,[pid]*n_win,[lobby]*n_win,tail.astype(int)))
    full_arr = np.concatenate([np.concatenate(mean_chunks,axis=0), np.concatenate(std_chunks,axis=0), np.concatenate(delta_chunks,axis=0)], axis=1)
    meta_df = pd.DataFrame(meta_records, columns=["seq_id","pid","source_lobby","future_interaction"])
    colnames = [f"{c}__mean" for c in cols]+[f"{c}__std" for c in cols]+[f"{c}__delta" for c in cols]
    feat_df = pd.DataFrame(full_arr, columns=colnames)
    return pd.concat([meta_df, feat_df], axis=1)

def full_metrics(y_true, y_pred, y_prob):
    pos_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    p_curve, r_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(r_curve, p_curve)
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = np.nan
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    return dict(positive_F1=round(pos_f1,4), precision=round(prec,4), recall=round(rec,4),
                PR_AUC=round(pr_auc,4), ROC_AUC=round(roc_auc,4) if roc_auc==roc_auc else None,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

results_path = f"{SCRATCH}/full45_results.csv"
results = pd.read_csv(results_path).to_dict("records") if os.path.exists(results_path) else []
done_keys = set((r["feature_group"], r["window_length_sec"], r["classifier"]) for r in results)
os.makedirs(f"{SCRATCH}/models_full45", exist_ok=True)

t_start = time.time()
MAX_SECONDS = 90

for g in GROUPS:
    for w in WINDOWS:
        remaining_here = [c for c in CLASSIFIERS if (g,w,c) not in done_keys]
        if not remaining_here:
            continue
        win_path = f"{SCRATCH}/windows_temporal/{g}_{w}_temporal.parquet"
        if os.path.exists(win_path):
            win_df = pd.read_parquet(win_path)
        else:
            win_df = build_window(g, w)
        win_df["seq_id"] = win_df["seq_id"].astype(str)
        feat_cols = [c for c in win_df.columns if c not in ("seq_id","pid","source_lobby","future_interaction")]
        train_df = win_df[win_df["seq_id"].isin(train_seq_ids)]
        val_df = win_df[win_df["seq_id"].isin(val_seq_ids)]
        test_df = win_df[win_df["seq_id"].isin(test_seq_ids)]
        X_train = train_df[feat_cols].values; y_train = train_df["future_interaction"].values
        X_val = val_df[feat_cols].values; y_val = val_df["future_interaction"].values
        X_test = test_df[feat_cols].values; y_test = test_df["future_interaction"].values
        n_pos, n_neg = np.sum(y_train==1), np.sum(y_train==0)
        scale_pos_weight = n_neg/n_pos if n_pos else 1.0
        del win_df

        for c_name in remaining_here:
            t0 = time.time()
            model_path = f"{SCRATCH}/models_full45/{g}_{w}_{c_name}.joblib"
            if c_name == "RandomForest":
                clf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_split=5, class_weight="balanced", random_state=42, n_jobs=-1)
            elif c_name == "LogisticRegression":
                clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42))
            else:
                clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=scale_pos_weight, eval_metric="logloss", random_state=42, n_jobs=-1)
            clf.fit(X_train, y_train)
            joblib.dump({"model": clf, "feature_cols": feat_cols, "window_name": w, "classifier_name": c_name, "feature_group": g}, model_path)
            for split_name, Xs, ys in [("within_location_val", X_val, y_val), ("cross_location_test", X_test, y_test)]:
                y_prob = clf.predict_proba(Xs)[:,1]
                y_pred = (y_prob >= 0.5).astype(int)
                m = full_metrics(ys, y_pred, y_prob)
                m.update(feature_group=g, window_length_sec=w, classifier=c_name, split=split_name,
                          n_samples=len(ys), positive_count=int(ys.sum()))
                results.append(m)
            pd.DataFrame(results).to_csv(results_path, index=False)
            print(f"{g} {w} {c_name} done in {time.time()-t0:.1f}s", flush=True)
            if time.time() - t_start > MAX_SECONDS:
                print("TIME BUDGET HIT, STOPPING THIS INVOCATION")
                raise SystemExit(0)
        if os.path.exists(win_path):
            os.remove(win_path)

print("ALL 45 CONFIGS DONE")
