import os, json, numpy as np, pandas as pd

ML_DIR = os.path.expanduser("~/mnt/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")

win_df = pd.read_parquet(f"{SCRATCH}/lobby2_test_fused_refined_0.5s.parquet")
y_prob = np.load(f"{SCRATCH}/lobby2_test_yprob.npy")
win_df["y_prob"] = y_prob
THR = 0.4
win_df["y_pred"] = (win_df["y_prob"] >= THR).astype(int)
win_df["y_true"] = win_df["future_interaction"]

def case(row):
    if row.y_true==0 and row.y_pred==1: return "FP"
    if row.y_true==1 and row.y_pred==0: return "FN"
    if row.y_true==1 and row.y_pred==1: return "TP"
    return "TN"
win_df["case"] = win_df.apply(case, axis=1)
print(win_df["case"].value_counts())

# key features to look at for explanation, using actual column names present
cand_cols = [c for c in win_df.columns if ("dist__mean" in c and "cart_to_spine_chest" in c)] + \
            [c for c in win_df.columns if "slow_walking_speed__mean" in c] + \
            [c for c in win_df.columns if "robot_head_to_spine_chest_dist__mean" in c]
print("explanation feature cols found:", cand_cols)

rows_out = []
rng = np.random.RandomState(7)

# FP: near-threshold, to show genuine ambiguity (not a confident wrong call)
fp = win_df[win_df.case=="FP"].copy()
fp["dist_to_thr"] = (fp.y_prob - THR).abs()
fp_sel = fp.sort_values("dist_to_thr").head(3)

# FN: look at ones with reasonably high probability among FN (closest misses) AND one clear miss
fn = win_df[win_df.case=="FN"].copy()
fn_near = fn.sort_values("y_prob", ascending=False).head(2)
fn_far = fn.sort_values("y_prob", ascending=True).head(1)
fn_sel = pd.concat([fn_near, fn_far])

# TP: confident correct catches
tp = win_df[win_df.case=="TP"].copy()
tp_sel = tp.sort_values("y_prob", ascending=False).head(2)

for _, r in pd.concat([fp_sel, fn_sel, tp_sel]).iterrows():
    out = {"case": r.case, "seq_id": r.seq_id, "pid": r.pid, "actual": int(r.y_true), "predicted": int(r.y_pred), "probability": round(float(r.y_prob),4)}
    for c in cand_cols:
        out[c] = round(float(r[c]),4)
    rows_out.append(out)

df_out = pd.DataFrame(rows_out)
df_out.to_csv(f"{ML_DIR}/outputs/failure_case_examples.csv", index=False)
print(df_out.to_string(index=False))
