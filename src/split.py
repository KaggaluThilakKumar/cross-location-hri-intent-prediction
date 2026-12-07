"""
4. split.py
Stage 4 of PAR-D Intent Prediction Pipeline.
Splits STRICTLY by seq_id (session level), never by row:
  - Lobby 1 sessions -> 80/20 Train/Validation split, stratified by session-level target prevalence.
  - Lobby 2 sessions -> 100% held out as cross-location test set.
Saves session split mapping to outputs/splits.json.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

CLEAN_DATA_PATH = os.path.join("outputs", "cleaned_data.parquet")
OUTPUT_DIR = "outputs"

def create_session_splits(clean_data_path=CLEAN_DATA_PATH, output_dir=OUTPUT_DIR, test_size=0.20, seed=42):
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(clean_data_path):
        raise FileNotFoundError(f"Cleaned dataset not found at {clean_data_path}. Run load_data.py first.")
        
    df = pd.read_parquet(clean_data_path)
    
    # Separate Lobby 1 and Lobby 2 sessions
    l1_df = df[df["source_lobby"] == "lobby_1"]
    l2_df = df[df["source_lobby"] == "lobby_2"]
    
    l1_seq_ids = [str(s) for s in l1_df["seq_id"].unique()]
    l2_seq_ids = [str(s) for s in l2_df["seq_id"].unique()]
    
    # Calculate session-level positive prevalence for stratification
    session_pos_counts = l1_df.groupby("seq_id")["future_interaction"].sum()
    session_strat_labels = (session_pos_counts > 0).astype(int)
    strat_array = [int(session_strat_labels.loc[s]) for s in l1_seq_ids]
    
    # Stratified train/val split on Lobby 1 sessions
    train_seq_ids, val_seq_ids = train_test_split(
        l1_seq_ids,
        test_size=test_size,
        random_state=seed,
        stratify=strat_array
    )
    
    train_seq_ids = list(train_seq_ids)
    val_seq_ids = list(val_seq_ids)
    test_seq_ids = list(l2_seq_ids)
    
    splits = {
        "train_seq_ids": train_seq_ids,
        "val_seq_ids": val_seq_ids,
        "test_seq_ids": test_seq_ids,
        "l1_total_sessions": len(l1_seq_ids),
        "l2_total_sessions": len(l2_seq_ids)
    }
    
    out_path = os.path.join(output_dir, "splits.json")
    with open(out_path, "w") as f:
        json.dump(splits, f, indent=2)
        
    # Verify strict session isolation (no overlap)
    train_set = set(train_seq_ids)
    val_set = set(val_seq_ids)
    test_set = set(test_seq_ids)
    
    assert len(train_set.intersection(val_set)) == 0, "ERROR: Overlap between Train and Val sessions!"
    assert len(train_set.intersection(test_set)) == 0, "ERROR: Overlap between Train and Test sessions!"
    assert len(val_set.intersection(test_set)) == 0, "ERROR: Overlap between Val and Test sessions!"
    
    print("\n" + "="*60)
    print("[split] SESSION SPLITTING COMPLETE (STRICTLY BY seq_id)")
    print(f"Lobby 1 Train Sessions: {len(train_seq_ids)} ({len(train_seq_ids)/len(l1_seq_ids):.1%})")
    print(f"Lobby 1 Validation Sessions: {len(val_seq_ids)} ({len(val_seq_ids)/len(l1_seq_ids):.1%})")
    print(f"Lobby 2 Held-Out Test Sessions: {len(test_seq_ids)} (100% held-out cross-location test set)")
    print(f"Saved session splits to: {out_path}")
    print("="*60 + "\n")
    
    return splits

if __name__ == "__main__":
    create_session_splits()
