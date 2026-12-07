import os, json, time, gc, numpy as np, pandas as pd, joblib
from numpy.lib.stride_tricks import sliding_window_view

ML_DIR = os.path.expanduser("~/mnt/ML")
SCRATCH = os.path.expanduser("~/scratch_ml")
G, W, W_ROWS = "fused_refined", "0.5s", 3
OUT = f"{SCRATCH}/lobby2_test_fused_refined_0.5s.parquet"

if os.path.exists(OUT):
    print("already built, skipping")
    raise SystemExit(0)

with open(f"{ML_DIR}/outputs/splits.json") as f:
    splits = json.load(f)
test_seq_ids = set(str(s) for s in splits["test_seq_ids"])

with open(f"{ML_DIR}/outputs/feature_sets.json") as f:
    fs = json.load(f)
cols = fs[G]
needed = list(dict.fromkeys(["seq_id","pid","source_lobby","future_interaction"] + cols))

t0 = time.time()
df = pd.read_parquet(f"{ML_DIR}/outputs/cleaned_data.parquet", columns=needed)
df = df[df["source_lobby"] == "lobby_2"].copy()
for c in cols:
    df[c] = df[c].astype(np.float32)
print(f"loaded lobby_2 rows: {len(df)} in {time.time()-t0:.1f}s", flush=True)

mean_chunks, std_chunks, delta_chunks, meta = [], [], [], []
for (seq_id, pid), track_df in df.groupby(["seq_id","pid"], sort=False):
    if len(track_df) < W_ROWS: continue
    vals = track_df[cols].values
    targets = track_df["future_interaction"].values
    sw = sliding_window_view(vals, window_shape=W_ROWS, axis=0)
    mean_chunks.append(sw.mean(axis=2).astype(np.float32))
    std_chunks.append(sw.std(axis=2).astype(np.float32))
    delta_chunks.append((sw[:,:,-1]-sw[:,:,0]).astype(np.float32))
    n_win = sw.shape[0]; tail = targets[W_ROWS-1:]
    meta.extend(zip([seq_id]*n_win, [pid]*n_win, tail.astype(int)))
del df; gc.collect()
print(f"windows built in {time.time()-t0:.1f}s", flush=True)

full_arr = np.concatenate([np.concatenate(mean_chunks,axis=0), np.concatenate(std_chunks,axis=0), np.concatenate(delta_chunks,axis=0)], axis=1)
meta_df = pd.DataFrame(meta, columns=["seq_id","pid","future_interaction"])
feat_cols = [f"{c}__mean" for c in cols]+[f"{c}__std" for c in cols]+[f"{c}__delta" for c in cols]
feat_df = pd.DataFrame(full_arr, columns=feat_cols)
win_df = pd.concat([meta_df, feat_df], axis=1)
win_df["seq_id"] = win_df["seq_id"].astype(str)
win_df = win_df[win_df["seq_id"].isin(test_seq_ids)].reset_index(drop=True)
print(f"filtered to test_seq_ids: {len(win_df)} rows (expect 55042)", flush=True)
win_df.to_parquet(OUT)
print("DONE, saved", OUT)
