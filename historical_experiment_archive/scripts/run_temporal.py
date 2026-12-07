import os, json, time, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_curve, auc, roc_auc_score

SCRATCH = os.path.expanduser("~/scratch_ml")
with open(f"{SCRATCH}/splits.json") as f:
    splits = json.load(f)
train_seq_ids = set(str(s) for s in splits["train_seq_ids"])
val_seq_ids = set(str(s) for s in splits["val_seq_ids"])
test_seq_ids = set(str(s) for s in splits["test_seq_ids"])

def metrics(y_true, y_pred, y_prob):
    pos_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    p_curve, r_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(r_curve, p_curve)
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = np.nan
    return dict(positive_F1=round(pos_f1,4), precision=round(prec,4), recall=round(rec,4),
                PR_AUC=round(pr_auc,4), ROC_AUC=round(roc_auc,4) if roc_auc==roc_auc else None)

results_path = f"{SCRATCH}/temporal_results.csv"
results = pd.read_csv(results_path).to_dict("records") if os.path.exists(results_path) else []
done_keys = set((r["window_length_sec"], r["classifier"]) for r in results)

for w_name in ["0.5s", "1.0s", "2.0s"]:
    needed = [c for c in ["RandomForest","LogisticRegression","XGBoost"] if (w_name,c) not in done_keys]
    if not needed:
        continue
    win_df = pd.read_parquet(f"{SCRATCH}/windows_temporal/window_{w_name}_temporal.parquet")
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

    for c_name in needed:
        t0 = time.time()
        model_path = f"{SCRATCH}/models/temporal_{w_name}_{c_name}.joblib"
        if os.path.exists(model_path):
            clf = joblib.load(model_path)["model"]
        else:
            if c_name == "RandomForest":
                clf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_split=5, class_weight="balanced", random_state=42, n_jobs=-1)
            elif c_name == "LogisticRegression":
                clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42))
            else:
                clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=scale_pos_weight, eval_metric="logloss", random_state=42, n_jobs=-1)
            clf.fit(X_train, y_train)
            joblib.dump({"model": clf, "feature_cols": feat_cols, "window_name": w_name, "classifier_name": c_name}, model_path)
        for split_name, Xs, ys in [("within_location_val", X_val, y_val), ("cross_location_test", X_test, y_test)]:
            y_prob = clf.predict_proba(Xs)[:,1]
            y_pred = (y_prob >= 0.5).astype(int)
            m = metrics(ys, y_pred, y_prob)
            m.update(feature_set="fused_refined_temporal", window_length_sec=w_name, classifier=c_name, split=split_name, n_samples=len(ys))
            results.append(m)
        pd.DataFrame(results).to_csv(results_path, index=False)
        print(f"{w_name} {c_name} done in {time.time()-t0:.1f}s", flush=True)
        break  # one classifier per invocation to stay well under the call timeout
    break
print("DONE-ONE-STEP")
