"""
run_all.py
Master execution script for the PAR-D Cross-Location HRI Intent Prediction Pipeline.
Executes Stages 1 through 6 sequentially:
  1. load_data.py
  2. features.py
  3. windows.py
  4. split.py
  5. train.py
  6. evaluate.py
"""

import sys
import time

from load_data import load_and_preprocess_data
from features import build_feature_sets
from windows import generate_window_datasets
from split import create_session_splits
from train import train_all_models
from evaluate import evaluate_all_pipeline

def main():
    t_start = time.time()
    print("\n" + "="*80)
    print("      PAR-D CROSS-LOCATION HRI INTENT PREDICTION PIPELINE")
    print("      Yale IMG PAR-D / Shutter Interaction Dataset (ICMI 2024)")
    print("="*80 + "\n")
    
    print(">>> STAGE 1: Data Loading & Preprocessing (load_data.py)")
    load_and_preprocess_data()
    
    print("\n>>> STAGE 2: Feature Set Definition (features.py)")
    build_feature_sets()
    
    print("\n>>> STAGE 3: Observation Window Extraction & Track Retention (windows.py)")
    generate_window_datasets()
    
    print("\n>>> STAGE 4: Session-Level Data Splitting (split.py)")
    create_session_splits()
    
    print("\n>>> STAGE 5: Multi-Model Training Grid (train.py)")
    train_all_models()
    
    print("\n>>> STAGE 6: Model Evaluation, Plotting & Report Generation (evaluate.py)")
    evaluate_all_pipeline()
    
    t_end = time.time()
    total_min = (t_end - t_start) / 60.0
    print("\n" + "="*80)
    print(f"PIPELINE RUN COMPLETE IN {total_min:.2f} MINUTES!")
    print("All outputs saved to the outputs/ directory:")
    print("  - outputs/cleaned_data.parquet")
    print("  - outputs/feature_sets.json")
    print("  - outputs/windows/")
    print("  - outputs/splits.json")
    print("  - outputs/models/")
    print("  - outputs/results_table.csv")
    print("  - outputs/plots/")
    print("  - outputs/RESULTS.md")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
