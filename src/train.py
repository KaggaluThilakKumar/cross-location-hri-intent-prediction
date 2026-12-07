"""
5. train.py
Stage 5 of PAR-D Intent Prediction Pipeline.
Trains 45 classifier configurations:
  3 Feature Sets (skeleton, relative, fused)
  x 5 Window Lengths (0.5s, 1s, 2s, 3s, 4s)
  x 3 Classifiers (Random Forest, Logistic Regression, XGBoost)
Fits each model on Lobby 1 Train split and saves trained models to outputs/models/.
"""

import os
import json
import time
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

FEATURE_SETS_PATH = os.path.join("outputs", "feature_sets.json")
SPLITS_PATH = os.path.join("outputs", "splits.json")
WINDOWS_DIR = os.path.join("outputs", "windows")
OUTPUT_DIR = "outputs"
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")

WINDOW_NAMES = ["0.5s", "1.0s", "2.0s", "3.0s", "4.0s"]
FEATURE_SET_NAMES = ["skeleton", "relative", "fused"]
CLASSIFIER_NAMES = ["RandomForest", "LogisticRegression", "XGBoost"]

def train_all_models(feature_sets_path=FEATURE_SETS_PATH,
                     splits_path=SPLITS_PATH,
                     windows_dir=WINDOWS_DIR,
                     models_dir=MODELS_DIR):
    os.makedirs(models_dir, exist_ok=True)
    t0 = time.time()
    
    if not os.path.exists(feature_sets_path):
        raise FileNotFoundError(f"Feature sets missing at {feature_sets_path}. Run features.py first.")
    if not os.path.exists(splits_path):
        raise FileNotFoundError(f"Splits missing at {splits_path}. Run split.py first.")
        
    with open(feature_sets_path, "r") as f:
        feature_sets = json.load(f)
    with open(splits_path, "r") as f:
        splits = json.load(f)
        
    train_seq_ids = set([str(s) for s in splits["train_seq_ids"]])
    
    total_configs = len(FEATURE_SET_NAMES) * len(WINDOW_NAMES) * len(CLASSIFIER_NAMES)
    print("\n" + "="*75)
    print(f"[train] STARTING TRAINING OF {total_configs} MODEL CONFIGURATIONS")
    print(f"3 Feature Sets x 5 Window Lengths x 3 Classifiers = {total_configs} total models")
    print(f"Training on Lobby 1 Train Split ({len(train_seq_ids)} sessions)")
    print("="*75)
    
    completed_count = 0
    
    for w_name in WINDOW_NAMES:
        win_file = os.path.join(windows_dir, f"window_{w_name}.parquet")
        if not os.path.exists(win_file):
            raise FileNotFoundError(f"Window dataset missing at {win_file}. Run windows.py first.")
            
        win_df = pd.read_parquet(win_file)
        win_df["seq_id"] = win_df["seq_id"].astype(str)
        
        # Filter for Lobby 1 Train split sessions
        train_df = win_df[win_df["seq_id"].isin(train_seq_ids)].copy()
        
        y_train = train_df["future_interaction"].values
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)
        
        if n_pos == 0:
            scale_pos_weight = 1.0
        else:
            scale_pos_weight = n_neg / n_pos
            
        for f_name in FEATURE_SET_NAMES:
            feat_cols = feature_sets[f_name]
            X_train = train_df[feat_cols].values
            
            for c_name in CLASSIFIER_NAMES:
                completed_count += 1
                model_filename = f"{f_name}_{w_name}_{c_name}.joblib"
                save_path = os.path.join(models_dir, model_filename)

                if os.path.exists(save_path):
                    print(f"[{completed_count:2d}/{total_configs}] SKIP (already trained) {c_name:<18s} | Window={w_name} | Feats={f_name:<8s}")
                    continue

                # Instantiate classifier with class imbalance weighting
                if c_name == "RandomForest":
                    clf = RandomForestClassifier(
                        n_estimators=100,
                        max_depth=12,
                        min_samples_split=5,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1
                    )
                elif c_name == "LogisticRegression":
                    clf = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            solver="lbfgs",
                            random_state=42
                        )
                    )
                elif c_name == "XGBoost":
                    clf = XGBClassifier(
                        n_estimators=100,
                        max_depth=6,
                        learning_rate=0.1,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1
                    )
                else:
                    raise ValueError(f"Unknown classifier: {c_name}")
                    
                t_fit_start = time.time()
                clf.fit(X_train, y_train)
                t_fit_end = time.time()
                
                # Save model artifact
                joblib.dump({
                    "model": clf,
                    "feature_set_name": f_name,
                    "feature_cols": feat_cols,
                    "window_name": w_name,
                    "classifier_name": c_name,
                    "scale_pos_weight": scale_pos_weight
                }, save_path)
                
                print(f"[{completed_count:2d}/{total_configs}] Trained {c_name:<18s} | Window={w_name} | Feats={f_name:<8s} ({t_fit_end - t_fit_start:.2f}s)")
                
    t1 = time.time()
    print("\n" + "="*75)
    print(f"[train] ALL {total_configs} MODELS SUCCESSFULLY TRAINED AND SAVED in {t1-t0:.2f} seconds.")
    print(f"Saved models to: {models_dir}")
    print("="*75 + "\n")

if __name__ == "__main__":
    train_all_models()
