import os, sys, json, time
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

df = pd.read_parquet("outputs/cleaned_data.parquet")
with open("outputs/feature_sets.json") as f:
    fs = json.load(f)
cols = fs["fused_refined_0.5s_only"]

WINDOW_CONFIGS = {"0.5s": 3, "1.0s": 5, "2.0s": 10}
target_windows = sys.argv[1:] if len(sys.argv) > 1 else list(WINDOW_CONFIGS.keys())

os.makedirs("outputs/windows_temporal", exist_ok=True)
grouped = df.groupby(["seq_id", "pid"], sort=False)
groups = list(grouped)
print(f"{len(groups)} tracks")

for w_name in target_windows:
    w_rows = WINDOW_CONFIGS[w_name]
    t0 = time.time()
    meta_records = []
    mean_chunks, std_chunks, delta_chunks = [], [], []

    for (seq_id, pid), track_df in groups:
        n_rows = len(track_df)
        if n_rows < w_rows:
            continue
        vals = track_df[cols].values.astype(np.float32)
        targets = track_df["future_interaction"].values
        lobby = track_df["source_lobby"].values[0]

        sw = sliding_window_view(vals, window_shape=w_rows, axis=0)  # (n_win, n_feat, w_rows)
        mean_chunks.append(sw.mean(axis=2))
        std_chunks.append(sw.std(axis=2))
        delta_chunks.append(sw[:, :, -1] - sw[:, :, 0])
        n_win = sw.shape[0]
        for i in range(n_win):
            meta_records.append((seq_id, pid, lobby, int(targets[i + w_rows - 1])))

    meta_df = pd.DataFrame(meta_records, columns=["seq_id","pid","source_lobby","future_interaction"])
    mean_arr = np.concatenate(mean_chunks, axis=0)
    std_arr = np.concatenate(std_chunks, axis=0)
    delta_arr = np.concatenate(delta_chunks, axis=0)
    mean_df = pd.DataFrame(mean_arr, columns=[f"{c}__mean" for c in cols])
    std_df = pd.DataFrame(std_arr, columns=[f"{c}__std" for c in cols])
    delta_df = pd.DataFrame(delta_arr, columns=[f"{c}__delta" for c in cols])
    out = pd.concat([meta_df, mean_df, std_df, delta_df], axis=1)
    tmp_path = f"outputs/windows_temporal/window_{w_name}_temporal.parquet.tmp"
    final_path = f"outputs/windows_temporal/window_{w_name}_temporal.parquet"
    out.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, final_path)
    print(f"{w_name}: {len(out)} rows, {out.shape[1]} cols, {time.time()-t0:.1f}s -> {final_path}")
