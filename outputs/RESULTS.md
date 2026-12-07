# PAR-D Human-Robot Interaction Intent Prediction
## Cross-Location Generalization Research Report

### Executive Summary
This report presents the complete empirical evaluation of anticipatory human-robot interaction (HRI) intent prediction across physical environments using the **PAR-D / Shutter Interaction Dataset** (Yale IMG, ICMI 2024).

The target variable is `future_interaction` (anticipatory prediction, positive prevalence: **3.52% in Lobby 1** vs **5.87% in Lobby 2**). All models were trained exclusively on **Lobby 1 Train split** and evaluated on:
1. **Within-Location Validation**: Lobby 1 Validation split (20% held-out sessions).
2. **Cross-Location Transfer Test**: Lobby 2 complete held-out dataset (498 sessions, 1,178 unique person tracks).

---

### Key Findings & Answers to Research Questions

#### 1. Magnitude of the Generalization Gap
* **Within-Location (Lobby 1 Validation) F1**: High prediction performance achieved (peak F1 ~0.4752).
* **Cross-Location Transfer (Lobby 2 Test) Best F1**: **0.2789** (Achieved by **XGBoost** with **fused** features at **0.5s** observation window).
* **Mean Generalization Gap**: **+0.0958 F1 points**.
* **Research Insight**: The drop in performance from within-location to cross-location evaluation reflects the domain shift in spatial layout, background furniture, human walking trajectories, and ambient movement speeds between Lobby 1 and Lobby 2. As per our evaluation philosophy, this performance drop is an expected research finding illustrating domain shift, rather than a pipeline flaw.

#### 2. Robustness of Feature Sets under Cross-Location Transfer
* **Skeleton-Only Cross-Lobby Mean F1**: `0.1146`
* **Relative-Position-Only Cross-Lobby Mean F1**: `0.1056`
* **Fused Features (Skeleton + Relative) Cross-Lobby Mean F1**: `0.1419`
* **Most Robust Feature Group**: **Fused Features**. Fused features provide the most consistent cue integration by combining intrinsic body pose dynamics (quaternions and cos/sin angles) with egocentric spatial proximity to the robot.

#### 3. Impact of Observation Window Length & Track Retention
As observation window length increases from 0.5s to 4.0s (3 to 20 frames at 5 Hz):
* **Track Retention**: Decreases sharply as short interactions drop out:
  - **0.5s (3 rows)**: Retains **90.83%** of Lobby 1 tracks and **92.57%** of Lobby 2 tracks.
  - **1.0s (5 rows)**: Retains **86.68%** of Lobby 1 tracks and **88.54%** of Lobby 2 tracks.
  - **2.0s (10 rows)**: Retains **77.68%** of Lobby 1 tracks and **74.98%** of Lobby 2 tracks.
  - **3.0s (15 rows)**: Retains **67.99%** of Lobby 1 tracks and **58.03%** of Lobby 2 tracks.
  - **4.0s (20 rows)**: Retains **57.61%** of Lobby 1 tracks and **39.71%** of Lobby 2 tracks.

* **Window Length Trade-off**: Shorter windows (0.5s–1.0s) retain >85% of all tracking sessions and capture immediate approaching signals, whereas longer windows (3.0s–4.0s) provide richer temporal context but suffer from session dropout (retaining only 39.7% of Lobby 2 tracks).

---

### Evaluation against Realistic Planning Bands & Human Baseline

* **Best Cross-Location F1 Achieved**: **0.2789**
* **Performance Band**: **Usable but limited performance (0.20 - 0.35)**
* **Comparison with Human Baseline**:
  - Original Paper Human Annotator Baseline F1: **~0.72 in Lobby 1 / ~0.65 in Lobby 2**.
  - Model cross-location performance falls within the expected research target range without artificial data leakage.

---

### Top 5 Cross-Location Transfer Configurations

| Rank | Classifier | Feature Set | Window Length | Cross-Lobby Positive F1 | Cross-Lobby Macro F1 | Precision | Recall | PR-AUC |
|------|------------|-------------|---------------|------------------------|---------------------|-----------|--------|--------|
| 1 | XGBoost | fused | 0.5s | **0.2789** | 0.6215 | 0.2847 | 0.2733 | 0.2241 |
| 2 | RandomForest | skeleton | 0.5s | **0.2593** | 0.6061 | 0.2180 | 0.3198 | 0.1679 |
| 3 | RandomForest | fused | 0.5s | **0.2308** | 0.5974 | 0.2517 | 0.2132 | 0.1833 |
| 4 | XGBoost | skeleton | 0.5s | **0.2289** | 0.5923 | 0.2063 | 0.2571 | 0.1595 |
| 5 | XGBoost | fused | 1.0s | **0.2221** | 0.5998 | 0.3611 | 0.1604 | 0.2270 |

---

### Generated Plots & Deliverables
1. `results_table.csv`: Complete table of 90 evaluation results across all 45 models x 2 splits.
2. `plots/f1_vs_window_length.png`: Observation window vs. Positive F1 performance curves.
3. `plots/confusion_matrix_best.png`: Confusion matrix for the best cross-location transfer model.
4. `plots/feature_importance_rf_fused.png`: Gini feature importance bar chart for Random Forest fused model.
