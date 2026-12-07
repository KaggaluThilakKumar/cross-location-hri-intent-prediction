import os, sys, json, time
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SCRATCH = os.path.expanduser("~/scratch_ml")
os.makedirs(f"{SCRATCH}/windows_temporal", exist_ok=True)

df = pd.read_parquet("outputs/cleaned_data.parquet")
with open("outputs/feature_sets.json") as f:
    fs = json.load(f)

WINDOW_ROWS = {"0.5s": 3, "1.0s": 5, "2.0s": 10, "3.0s": 15, "4.0s": 20}

group_name = sys.argv[1]   # skeleton_refined | relative_refined | fused_refined
window_names = sys.argv[2:]  # e.g. 3.0s 4.0s
cols = fs[group_name]
grouped = list(df.groupby(["seq_id", "pid"], sort=False))

for w_name in window_names:
    out_path = f"{SCRATCH}/windows_temporal/{group_name}_{w_name}_temporal.parquet"
    if os.path.exists(out_path):
        print(f"SKIP {group_name} {w_name} (exists)")
        continue
    w_rows = WINDOW_ROWS[w_name]
    t0 = time.time()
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
    out = pd.concat([meta_df, feat_df], axis=1)
    out.to_parquet(out_path, index=False)
    print(f"{group_name} {w_name}: {out.shape}, {time.time()-t0:.1f}s")
