"""
1. load_data.py
Stage 1 of PAR-D Intent Prediction Pipeline.
Loads CSV files from Lobby 1 and Lobby 2 in-place, tags source lobby, cleans dead/missing columns,
imputes velocity/skeleton fields, and saves clean dataset to outputs/cleaned_data.parquet.
"""

import os
import glob
import time
import pandas as pd
import numpy as np

# Data Locations (Read in-place, do not move/copy)
LOBBY_1_PATH = r"C:\Users\kagga\Documents\PAR-D-Dataset\lobby_1\all_files_csv"
LOBBY_2_PATH = r"C:\Users\kagga\Documents\PAR-D-Dataset\lobby_2\all_files_csv"
OUTPUT_DIR = "outputs"

# Columns to drop explicitly
DEAD_COLS = ["speech", "bt"]

# High missingness / non-joint columns to drop with explicit justification:
# - gaze_pos_x/y/z: ~83% missing in full dataset
# - greeting / fsm_state: ~71-72% missing, non-spatial
# - joint_0..3: 100% missing in Lobby 2
HIGH_MISSING_COLS = [
    "gaze_pos_x", "gaze_pos_y", "gaze_pos_z",
    "greeting", "fsm_state",
    "joint_0", "joint_1", "joint_2", "joint_3"
]

# Raw string matrix columns to drop (clean scalar x,y,z float columns exist)
RAW_STR_COLS = [
    "cart_0", "cart_1", "cart_2", "cart_3",
    "robot_base_0", "robot_base_1", "robot_base_2", "robot_base_3",
    "robot_head_0", "robot_head_1", "robot_head_2", "robot_head_3"
]

def load_and_preprocess_data(l1_dir=LOBBY_1_PATH, l2_dir=LOBBY_2_PATH, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    t0 = time.time()
    
    l1_files = sorted(glob.glob(os.path.join(l1_dir, "*.csv")))
    l2_files = sorted(glob.glob(os.path.join(l2_dir, "*.csv")))
    
    print(f"[load_data] Found {len(l1_files)} files in Lobby 1 and {len(l2_files)} files in Lobby 2.")
    
    # Load Lobby 1 CSVs
    print("[load_data] Loading Lobby 1 files...")
    l1_dfs = [pd.read_csv(f, low_memory=False) for f in l1_files]
    df_l1 = pd.concat(l1_dfs, ignore_index=True)
    df_l1 = df_l1.assign(source_lobby="lobby_1")
    
    # Load Lobby 2 CSVs
    print("[load_data] Loading Lobby 2 files...")
    l2_dfs = [pd.read_csv(f, low_memory=False) for f in l2_files]
    df_l2 = pd.concat(l2_dfs, ignore_index=True)
    df_l2 = df_l2.assign(source_lobby="lobby_2")
    
    df_all = pd.concat([df_l1, df_l2], ignore_index=True)
    print(f"[load_data] Combined raw dataset shape: {df_all.shape}")
    
    # Drop dead, high-missingness, and raw string columns
    cols_to_drop = [c for c in DEAD_COLS + HIGH_MISSING_COLS + RAW_STR_COLS if c in df_all.columns]
    print(f"[load_data] Dropping {len(cols_to_drop)} dead/missing/unparsed string columns: {cols_to_drop}")
    df_all.drop(columns=cols_to_drop, inplace=True)
    
    # Handle boolean buttons
    for button_col in ["button2", "button3", "button_press"]:
        if button_col in df_all.columns:
            df_all[button_col] = df_all[button_col].astype(float).fillna(0.0)
            
    non_feature_metadata = [
        "seq_id", "pid", "original_file_name", "original_frame_id", "pkl_file",
        "resampled_timestamp", "skel_timestamp", "shutter_timestamp", "tf_timestamp", "timestamp", "feng_time",
        "future_interaction", "future_interaction_4_sec", "currently_interacting", "interacting",
        "interacting_delayed", "has_interacted", "will_interact", "engaged_smoothed", "button_pressed", "is_button_presser",
        "shutter_action", "shutter_action_greeting", "shutter_action_greeting_follow", "shutter_action_greeting_gaze_only",
        "shutter_action_greeting_ignore", "shutter_action_missing", "shutter_action_waiting", "source_lobby"
    ]
    
    numeric_feature_cols = [c for c in df_all.columns if c not in non_feature_metadata]
    print(f"[load_data] Imputing partially missing values across {len(numeric_feature_cols)} feature columns...")
    
    # Convert all feature columns to float64
    for col in numeric_feature_cols:
        df_all[col] = pd.to_numeric(df_all[col], errors="coerce")
        
    # Grouped forward-fill and backward-fill per track
    df_all[numeric_feature_cols] = df_all.groupby(["seq_id", "pid"])[numeric_feature_cols].ffill().bfill()
    
    # Fill remaining NaNs (if any entire track has NaN for a feature) with global median
    remaining_nans = df_all[numeric_feature_cols].isnull().sum().sum()
    if remaining_nans > 0:
        print(f"[load_data] Filling {remaining_nans} remaining NaNs with feature medians...")
        df_all[numeric_feature_cols] = df_all[numeric_feature_cols].fillna(df_all[numeric_feature_cols].median())
        
    out_path = os.path.join(output_dir, "cleaned_data.parquet")
    df_all.to_parquet(out_path, index=False)
    
    t1 = time.time()
    print("\n" + "="*60)
    print(f"[load_data] DATA LOAD & PREPROCESSING COMPLETE in {t1-t0:.2f} seconds.")
    print(f"Saved to: {out_path}")
    print(f"Total rows: {len(df_all)}")
    print(f"Lobby 1 rows: {len(df_all[df_all['source_lobby'] == 'lobby_1'])}, positive rate: {df_all[df_all['source_lobby'] == 'lobby_1']['future_interaction'].mean():.4%}")
    print(f"Lobby 2 rows: {len(df_all[df_all['source_lobby'] == 'lobby_2'])}, positive rate: {df_all[df_all['source_lobby'] == 'lobby_2']['future_interaction'].mean():.4%}")
    print("="*60 + "\n")
    return df_all

if __name__ == "__main__":
    load_and_preprocess_data()
