"""
3. windows.py
Stage 3 of PAR-D Intent Prediction Pipeline.
For observation-window lengths: 0.5s, 1s, 2s, 3s, 4s (3, 5, 10, 15, 20 rows at 5 Hz),
truncates/aggregates each session's track to that window length.
Reports and logs track retention counts and percentages per window length.
Saves windowed datasets to outputs/windows/ and retention report to outputs/retention_report.json.
"""

import os
import json
import time
import pandas as pd
import numpy as np

CLEAN_DATA_PATH = os.path.join("outputs", "cleaned_data.parquet")
FEATURE_SETS_PATH = os.path.join("outputs", "feature_sets.json")
OUTPUT_DIR = "outputs"
WINDOWS_DIR = os.path.join(OUTPUT_DIR, "windows")

WINDOW_CONFIGS = [
    {"name": "0.5s", "rows": 3, "sec": 0.5},
    {"name": "1.0s", "rows": 5, "sec": 1.0},
    {"name": "2.0s", "rows": 10, "sec": 2.0},
    {"name": "3.0s", "rows": 15, "sec": 3.0},
    {"name": "4.0s", "rows": 20, "sec": 4.0},
]

def generate_window_datasets(clean_data_path=CLEAN_DATA_PATH,
                             feature_sets_path=FEATURE_SETS_PATH,
                             output_dir=OUTPUT_DIR):
    os.makedirs(WINDOWS_DIR, exist_ok=True)
    t0 = time.time()
    
    if not os.path.exists(clean_data_path):
        raise FileNotFoundError(f"Cleaned dataset not found at {clean_data_path}. Run load_data.py first.")
    if not os.path.exists(feature_sets_path):
        raise FileNotFoundError(f"Feature sets mapping not found at {feature_sets_path}. Run features.py first.")
        
    df = pd.read_parquet(clean_data_path)
    with open(feature_sets_path, "r") as f:
        feature_sets = json.load(f)
        
    fused_features = feature_sets["fused"]
    
    # Calculate baseline track counts
    l1_tracks = df[df["source_lobby"] == "lobby_1"].groupby(["seq_id", "pid"]).size()
    l2_tracks = df[df["source_lobby"] == "lobby_2"].groupby(["seq_id", "pid"]).size()
    
    total_l1_tracks = len(l1_tracks)
    total_l2_tracks = len(l2_tracks)
    
    retention_report = {}
    
    print("\n" + "="*70)
    print(f"[windows] STARTING OBSERVATION WINDOW AGGREGATION")
    print(f"Total baseline tracks: Lobby 1 = {total_l1_tracks}, Lobby 2 = {total_l2_tracks}")
    print("="*70)
    
    for cfg in WINDOW_CONFIGS:
        w_name = cfg["name"]
        w_rows = cfg["rows"]
        
        # Track retention counts
        l1_retained = (l1_tracks >= w_rows).sum()
        l2_retained = (l2_tracks >= w_rows).sum()
        
        l1_ret_pct = (l1_retained / total_l1_tracks) * 100.0 if total_l1_tracks > 0 else 0.0
        l2_ret_pct = (l2_retained / total_l2_tracks) * 100.0 if total_l2_tracks > 0 else 0.0
        
        retention_report[w_name] = {
            "window_rows": w_rows,
            "window_sec": cfg["sec"],
            "l1_total_tracks": total_l1_tracks,
            "l1_retained_tracks": int(l1_retained),
            "l1_retention_pct": round(l1_ret_pct, 2),
            "l2_total_tracks": total_l2_tracks,
            "l2_retained_tracks": int(l2_retained),
            "l2_retention_pct": round(l2_ret_pct, 2)
        }
        
        print(f"\n[windows] Processing Window {w_name} ({w_rows} rows / {cfg['sec']}s at 5 Hz):")
        print(f"  Lobby 1 track retention: {l1_retained}/{total_l1_tracks} ({l1_ret_pct:.2f}%)")
        print(f"  Lobby 2 track retention: {l2_retained}/{total_l2_tracks} ({l2_ret_pct:.2f}%)")
        
        # Fast vectorized matrix assembly
        meta_records = []
        feature_matrix_list = []
        
        grouped = df.groupby(["seq_id", "pid"])
        
        for (seq_id, pid), track_df in grouped:
            n_rows = len(track_df)
            if n_rows < w_rows:
                continue
            
            vals = track_df[fused_features].values
            targets = track_df["future_interaction"].values
            lobbies = track_df["source_lobby"].values
            
            for i in range(0, n_rows - w_rows + 1, 1):
                win_mean = vals[i : i + w_rows].mean(axis=0)
                target = targets[i + w_rows - 1]
                lobby = lobbies[i + w_rows - 1]
                
                feature_matrix_list.append(win_mean)
                meta_records.append((seq_id, pid, lobby, int(target)))
                
        meta_df = pd.DataFrame(meta_records, columns=["seq_id", "pid", "source_lobby", "future_interaction"])
        feat_df = pd.DataFrame(np.array(feature_matrix_list, dtype=np.float32), columns=fused_features)
        win_df = pd.concat([meta_df, feat_df], axis=1)
        
        out_file = os.path.join(WINDOWS_DIR, f"window_{w_name}.parquet")
        win_df.to_parquet(out_file, index=False)
        
        l1_win_rows = len(win_df[win_df["source_lobby"] == "lobby_1"])
        l2_win_rows = len(win_df[win_df["source_lobby"] == "lobby_2"])
        l1_win_pos = win_df[win_df["source_lobby"] == "lobby_1"]["future_interaction"].mean() if l1_win_rows > 0 else 0.0
        l2_win_pos = win_df[win_df["source_lobby"] == "lobby_2"]["future_interaction"].mean() if l2_win_rows > 0 else 0.0
        
        print(f"  Extracted {len(win_df)} window samples -> Saved: {out_file}")
        print(f"  L1 window samples: {l1_win_rows} (positive rate = {l1_win_pos:.4%})")
        print(f"  L2 window samples: {l2_win_rows} (positive rate = {l2_win_pos:.4%})")
        
    report_file = os.path.join(OUTPUT_DIR, "retention_report.json")
    with open(report_file, "w") as f:
        json.dump(retention_report, f, indent=2)
        
    t1 = time.time()
    print("\n" + "="*70)
    print(f"[windows] WINDOW AGGREGATION COMPLETE in {t1-t0:.2f} seconds.")
    print(f"Saved retention report to: {report_file}")
    print("="*70 + "\n")
    return retention_report

if __name__ == "__main__":
    generate_window_datasets()
