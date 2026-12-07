import os, sys, json, hashlib
import numpy as np, pandas as pd, joblib
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_curve, auc, roc_auc_score, confusion_matrix

ML = os.path.expanduser("~/mnt/Desktop/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")
VER = os.path.expanduser("~/mnt/Desktop/ML-PathA-Verification")

log = []
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.append(s)

P("="*70)
P("STAGE 3.1 — PREDICTION FILE INTEGRITY: outputs/lobby2_test_predictions.csv")
P("="*70)
real_path = f"{ML}/outputs/lobby2_test_predictions.csv"
df_real = pd.read_csv(real_path)
P("path:", real_path)
P("row_count:", len(df_real))
P("columns:", list(df_real.columns))
P("dtype y_prob:", df_real["y_prob"].dtype)
P("future_interaction value_counts:", dict(df_real["future_interaction"].value_counts()))
P("missing values per column:", dict(df_real.isna().sum()))
P("y_prob min/max:", df_real["y_prob"].min(), df_real["y_prob"].max())
P("invalid y_prob (outside [0,1] or NaN):", int(((df_real["y_prob"]<0)|(df_real["y_prob"]>1)|(df_real["y_prob"].isna())).sum()))
dup_full = df_real.duplicated().sum()
dup_seqpid = df_real.duplicated(subset=["seq_id","pid"]).sum()
P("fully duplicate rows (all columns identical):", int(dup_full))
P("rows sharing seq_id+pid with another row (expected: many, legitimate multiple windows per session):", int(dup_seqpid))
P("unique (seq_id,pid) pairs:", df_real[["seq_id","pid"]].drop_duplicates().shape[0])

P("")
P("="*70)
P("STAGE 3.2 — INDEPENDENT METRIC RECOMPUTATION FROM SAVED predictions.csv, thr=0.4")
P("="*70)
y_true = df_real["future_interaction"].values
y_prob_saved = df_real["y_prob"].values
def metrics_at(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    pos_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    p_curve, r_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(r_curve, p_curve)
    roc_auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    return dict(threshold=thr, F1=round(float(pos_f1),4), precision=round(float(prec),4), recall=round(float(rec),4),
                PR_AUC=round(float(pr_auc),4), ROC_AUC=round(float(roc_auc),4),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), n=len(y_true), n_pos=int(y_true.sum()))

m_from_saved = metrics_at(y_true, y_prob_saved, 0.4)
P("Recomputed from SAVED predictions.csv at thr=0.4:", json.dumps(m_from_saved))

FROZEN = dict(threshold=0.4, F1=0.3371, precision=0.3135, recall=0.3645, PR_AUC=0.2890, ROC_AUC=0.8801,
              TN=50252, FP=2126, FN=1693, TP=971, n=55042, n_pos=2664)
P("FROZEN (Section 4 authoritative):", json.dumps(FROZEN))
diffs = {k: (m_from_saved[k]-FROZEN[k] if isinstance(FROZEN[k],(int,float)) else None) for k in FROZEN if k!="threshold"}
P("Exact differences (recomputed - frozen):", json.dumps(diffs))

P("")
P("="*70)
P("STAGE 2.2 — CANDIDATE MODEL METADATA (read-only joblib.load)")
P("="*70)
def describe_model(path, label):
    P(f"--- {label}: {path} ---")
    if not os.path.exists(path):
        P("  DOES NOT EXIST")
        return None
    sz = os.path.getsize(path)
    h = hashlib.sha256(open(path,'rb').read()).hexdigest()
    P("  size_bytes:", sz, " sha256:", h)
    try:
        b = joblib.load(path)
        if isinstance(b, dict):
            P("  bundle keys:", list(b.keys()))
            if "feature_cols" in b:
                P("  n_features:", len(b["feature_cols"]))
                P("  feature_cols[:5]:", b["feature_cols"][:5])
            if "window_name" in b: P("  window_name:", b["window_name"])
            if "classifier_name" in b: P("  classifier_name:", b["classifier_name"])
            if "feature_group" in b: P("  feature_group:", b["feature_group"])
            if "model" in b:
                m = b["model"]
                P("  model class:", type(m).__name__)
                try:
                    P("  model params:", json.dumps(m.get_params(), default=str))
                except Exception as e:
                    P("  model params: <error>", e)
        else:
            P("  loaded object type:", type(b).__name__, "(not a dict bundle)")
        return b
    except Exception as e:
        P("  LOAD FAILED:", repr(e))
        return None

candA_path = f"{ML}/outputs/models/fused_refined_0.5s_XGBoost.joblib"
candB_path = f"{ML}/outputs/models_full45/fused_refined_0.5s_XGBoost.joblib"
bundleA = describe_model(candA_path, "CANDIDATE A")
bundleB = describe_model(candB_path, "CANDIDATE B")

P("")
P("="*70)
P("STAGE 3.3 — CANDIDATE B PREDICTION REPRODUCTION (cached test-window parquet)")
P("="*70)
parquet_path = f"{SCRATCH}/lobby2_test_fused_refined_0.5s.parquet"
P("cached test-window parquet:", parquet_path, "exists:", os.path.exists(parquet_path))
if bundleB is not None and os.path.exists(parquet_path):
    win_df = pd.read_parquet(parquet_path)
    P("win_df shape:", win_df.shape)
    P("win_df row count matches saved predictions row count:", len(win_df)==len(df_real))
    align_ok = (win_df["seq_id"].values == df_real["seq_id"].values).all() and \
               (win_df["pid"].values == df_real["pid"].values).all() and \
               (win_df["future_interaction"].values == df_real["future_interaction"].values).all()
    P("row-order alignment (seq_id,pid,future_interaction identical row-for-row vs saved CSV):", bool(align_ok))

    feat_cols = bundleB["feature_cols"]
    missing = [c for c in feat_cols if c not in win_df.columns]
    extra_needed = len(feat_cols)
    P("candidate B expects n_features:", extra_needed, " missing from parquet:", len(missing))
    if not missing:
        X_test = win_df[feat_cols].values
        P("X_test shape:", X_test.shape)
        y_prob_repro = bundleB["model"].predict_proba(X_test)[:,1]
        np.save(f"{VER}/stage3_candB_yprob_reproduced.npy", y_prob_repro)
        diff = np.abs(y_prob_repro - (y_prob_saved if align_ok else np.nan))
        P("max_abs_prob_diff vs saved CSV:", float(np.nanmax(diff)) if align_ok else "N/A (row misalignment)")
        P("mean_abs_prob_diff vs saved CSV:", float(np.nanmean(diff)) if align_ok else "N/A (row misalignment)")
        exact_match = int((diff < 1e-9).sum()) if align_ok else None
        P("rows with prob diff < 1e-9:", exact_match, "/", len(diff))
        m_repro = metrics_at(win_df["future_interaction"].values, y_prob_repro, 0.4)
        P("Recomputed metrics from INDEPENDENTLY REPRODUCED candidate-B probabilities, thr=0.4:", json.dumps(m_repro))
        pd.DataFrame({"seq_id":win_df["seq_id"],"pid":win_df["pid"],"future_interaction":win_df["future_interaction"],
                      "y_prob_saved": y_prob_saved if align_ok else np.nan,
                      "y_prob_reproduced_candB": y_prob_repro,
                      "abs_diff": diff}).to_csv(f"{VER}/stage3_candB_reproduction_comparison.csv", index=False)
        P("Saved comparison CSV to verification directory.")
    else:
        P("Cannot reproduce: parquet missing required feature columns:", missing[:10], "...")
else:
    P("Cannot attempt reproduction: missing bundle or parquet.")

with open(f"{VER}/stage3_raw_log.txt","w") as f:
    f.write("\n".join(log))
print("DONE")
