import os, pandas as pd, numpy as np
ML = os.path.expanduser("~/mnt/Desktop/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")
df = pd.read_csv(f"{ML}/outputs/lobby2_test_predictions.csv")
win = pd.read_parquet(f"{SCRATCH}/lobby2_test_fused_refined_0.5s.parquet")

dup_mask = df.duplicated(keep=False)
print("rows involved in full-column duplication (either copy):", dup_mask.sum())
dup_groups = df[dup_mask].groupby(list(df.columns)).size().reset_index(name="count")
print("number of distinct duplicate groups:", len(dup_groups))
print(dup_groups.sort_values("count", ascending=False).head(5).to_string())

# take first duplicate group, find its row indices, compare full feature vectors
first_key = dup_groups.iloc[0]
idx = df.index[(df["seq_id"]==first_key["seq_id"]) & (df["pid"]==first_key["pid"]) & (df["y_prob"]==first_key["y_prob"])].tolist()
print("example duplicate group row indices:", idx[:6], "seq_id=", first_key["seq_id"], "pid=", first_key["pid"])
feat_cols = [c for c in win.columns if c not in ("seq_id","pid","future_interaction")]
sub = win.iloc[idx][feat_cols]
print("are underlying FEATURE VECTORS also fully identical across this duplicate group?", sub.drop_duplicates().shape[0]==1, " (", sub.drop_duplicates().shape[0], "unique feature rows out of", len(sub), ")")

# how many sessions (seq_id) does Lobby-2 test actually have vs unique (seq_id,pid)?
print("unique seq_id (sessions) in test set:", df["seq_id"].nunique())
print("unique (seq_id,pid):", df[["seq_id","pid"]].drop_duplicates().shape[0])
print("avg windows per (seq_id,pid):", round(len(df)/df[["seq_id","pid"]].drop_duplicates().shape[0],2))
