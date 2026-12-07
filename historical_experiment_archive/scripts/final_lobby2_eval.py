import os, json, joblib, numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_curve, auc, roc_auc_score, confusion_matrix

ML_DIR = os.path.expanduser("~/mnt/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")

bundle = joblib.load(f"{SCRATCH}/models_full45/fused_refined_0.5s_XGBoost.joblib")
clf, feat_cols = bundle["model"], bundle["feature_cols"]

win_df = pd.read_parquet(f"{SCRATCH}/lobby2_test_fused_refined_0.5s.parquet")
# column order must match training order exactly
X_test = win_df[feat_cols].values
y_test = win_df["future_interaction"].values

y_prob = clf.predict_proba(X_test)[:,1]
np.save(f"{SCRATCH}/lobby2_test_yprob.npy", y_prob)
np.save(f"{SCRATCH}/lobby2_test_ytrue.npy", y_test)
win_df[["seq_id","pid","future_interaction"]].assign(y_prob=y_prob).to_csv(f"{ML_DIR}/outputs/lobby2_test_predictions.csv", index=False)

with open(f"{SCRATCH}/selected_threshold.json") as f:
    sel = json.load(f)
NEW_THR = sel["selected_threshold"]
OLD_THR = 0.5

def metrics_at(thr):
    y_pred = (y_prob >= thr).astype(int)
    pos_f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    p_curve, r_curve, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(r_curve, p_curve)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    return dict(threshold=thr, positive_F1=round(pos_f1,4), precision=round(prec,4), recall=round(rec,4),
                PR_AUC=round(pr_auc,4), ROC_AUC=round(roc_auc,4), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                n_samples=len(y_test), positive_count=int(y_test.sum()))

old_m = metrics_at(OLD_THR)
new_m = metrics_at(NEW_THR)
print("OLD (threshold=0.5):", old_m)
print("NEW (threshold=%.1f, selected via Lobby-1-only CV):" % NEW_THR, new_m)

pd.DataFrame([dict(version="OLD (thr=0.5, original reported)", **old_m),
              dict(version="NEW (thr=%.1f, Lobby-1-CV-selected, FINAL)"%NEW_THR, **new_m)]).to_csv(
    f"{ML_DIR}/outputs/final_lobby2_threshold_comparison.csv", index=False)
print("saved comparison csv")
