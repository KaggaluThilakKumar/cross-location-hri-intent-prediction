# Cross-Location Generalization of Human-Robot Interaction Intent Prediction

**B.Tech Research Project — Final Submission**

K. Thilak Kumar (RAE24026) · K. Sai Kowshik (RAE24035)
Department of Robotics and Artificial Intelligence
Amrita Vishwa Vidyapeetham, Bengaluru

---

## 1. What this project asks

Can a model trained on human movement and human–robot relative-position
information in **one physical environment** predict upcoming human–robot
interaction in a **different** physical environment?

Using the PAR-D / Shutter Interaction Dataset, which contains two lobby
deployments of the same robot, the model is trained entirely on **Lobby 1**
and evaluated **exactly once**, after every decision was frozen, on the
held-out **Lobby 2** deployment.

## 2. Headline result

| Metric | Held-out Lobby 2 |
|---|---:|
| Positive-class F1 | **0.3371** |
| Precision | 0.3135 |
| Recall | 0.3645 |
| PR-AUC | 0.2890 |
| ROC-AUC | 0.8801 |

| Confusion cell | Count |
|---|---:|
| True negatives | 50,252 |
| False positives | 2,126 |
| False negatives | 1,693 |
| True positives | 971 |
| **Total evaluated** | **55,042** |

**The finding is the gap between two of these numbers.** A ROC-AUC of 0.8801
in an environment the model has never seen means the anticipatory behavioural
signal genuinely transfers. An F1 of 0.3371 at a fixed cut-off means a
*decision threshold* calibrated in one location does not. The practical
implication is to deploy such a model as a ranking or priority signal, or to
recalibrate its threshold per site, rather than relying on a fixed global
cut-off.

## 3. Four things this project does not claim

1. **`future_interaction` is an observable dataset label**, used as a proxy
   for upcoming interaction. It is **not** a measurement of human
   psychological intent.
2. **No physical robot and no real-time camera or sensing** were used at any
   point. The demonstration is an offline replay of stored dataset samples.
3. **Lobby 2 was not untouched throughout development.** The
   orientation-pruning threshold of 0.6 was selected after Lobby 2 had already
   been examined during an earlier exploratory stage. The reported figures are
   therefore a plausible but slightly optimistic estimate of clean
   cross-location performance. This is analysed in full in the report
   (Section 21.1), the presentation (slide 13) and the demonstration
   (Limitations tab).
4. **That selection bias is corroborated, not eliminated.** A dedicated
   leakage-controlled re-run of the pruning decision using Lobby 1 alone
   (Phase 8 — 10 thresholds × 5 seeds × 5 folds, 250 fits) found
   threshold 0.6 never significantly worse than any alternative, significantly
   better than aggressive pruning (0.2 and 0.3), 2nd of 10 on the
   pre-registered selector and 1st of 10 at the frozen 0.4 operating point.
   Thresholds from 0.4 upward are statistically and practically
   indistinguishable. Two caveats are essential: 0.6 was **not** the argmax of
   the pre-registered rule, and the pruning statistic `lobby_shift` is itself
   the standardized mean difference between Lobby 1 and Lobby 2
   distributions — so it **incorporates Lobby 2 distribution information by
   construction**, and only the threshold *value* was leakage-controlled, not
   the criterion. The frozen model was trained under the original
   Lobby-2-informed procedure, and **the historical selection bias therefore
   remains**. Full detail: `06_Documentation/PHASE8_FINDINGS_REPORT.md` and
   report Section 21.2.

## 4. Folder contents

```
FINAL_SUBMISSION/
├── 01_Final_Report/          Report in Word, PDF and editable Markdown
├── 02_Final_Presentation/    15-slide deck (PPTX + PDF), figures, builders
├── 03_Demo_Application/      Streamlit demonstration — runnable as shipped
├── 04_Source_Code/           Research pipeline + historical experiment scripts
├── 05_Research_Results/      Frozen model, frozen config, every result file
├── 06_Documentation/         Verification reports, status, changelog, inventory
├── FINAL_README.md           This file
├── FINAL_PROJECT_AUDIT.md    What was tested, and what the result was
└── SUBMISSION_MANIFEST.json  SHA-256 of every file in this folder
```

### Where to start

| If you want to… | Open |
|---|---|
| Read the work | `01_Final_Report/FINAL_PROJECT_REPORT.pdf` |
| See the slides | `02_Final_Presentation/FINAL_REVIEW_PRESENTATION.pdf` |
| Run the demonstration | `03_Demo_Application/README.md` |
| Check what was verified | `FINAL_PROJECT_AUDIT.md` |
| Inspect the frozen configuration | `05_Research_Results/final_frozen_config.json` |

## 5. Running the demonstration

The demonstration is **self-contained in this folder** — it finds the frozen
model and the frozen predictions in `05_Research_Results/` automatically.

From Windows PowerShell, in `FINAL_SUBMISSION\03_Demo_Application`:

```powershell
py -3.13 -m venv .venv-demo
```

```powershell
.\.venv-demo\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv-demo\Scripts\python.exe -m streamlit run app.py
```

To run the verification suite instead:

```powershell
.\.venv-demo\Scripts\python.exe test_demo.py
```

Expect **57 / 57 checks passed** when run from this folder (58 / 58 in the
full project directory — the extra check is a SHA-256 integrity test on the
315 MB cached evaluation parquet, which is not shipped here; see Section 6).

`03_Demo_Application/README.md` documents the panels, the design decisions,
troubleshooting and the known limitations in full.

## 6. Large files not included, and where they are

Four files were excluded for size. Everything needed to read, run and verify
the submission is present without them; they are required only to rebuild the
feature cache from scratch.

| File | Size | Needed for |
|---|---|---|
| `historical_experiment_archive\cached_data\lobby2_test_fused_refined_0.5s.parquet` | 315 MB | `run_frozen_evaluation.py`, `prepare_demo_data.py` |
| `historical_experiment_archive\cached_data\fused_refined_0.5s_l1_window.parquet` | 296 MB | Lobby 1 training windows |
| `outputs\cleaned_data.parquet` | large | Cleaned frame-level data |
| `ML_COMPRESSED.zip` | 1.73 GB | Raw dataset archive |

All four remain in the main project directory,
`C:\Users\kagga\OneDrive\Documents\Desktop\ML`.

### Reproducing the frozen evaluation from the full project directory

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML"; .\.venv\Scripts\python.exe run_frozen_evaluation.py
```

The script loads the frozen model and the reconstructed feature list, builds
the expected 1,053-column interface and cross-checks it against the model's
own stored `feature_cols`, scores the cached Lobby 2 parquet, and reports the
raw difference against every frozen reference value — whatever that difference
turns out to be.

## 7. The frozen configuration

| Parameter | Value |
|---|---|
| Dataset | PAR-D / Shutter Interaction Dataset, two lobby deployments |
| Protocol | Lobby 1 train + validation; Lobby 2 held out, scored once |
| Target | `future_interaction` |
| Feature group | `fused_refined` — 351 base features |
| Temporal representation | mean + std + delta → 1,053 inputs |
| Observation window | 0.5 s |
| Classifier | XGBoost (100 estimators, max_depth 6, lr 0.1, logloss, seed 42) |
| `scale_pos_weight` | 34.2475 — train-fold class ratio |
| Orientation-pruning threshold | 0.6 |
| Classification threshold | 0.4 |
| Model file | `05_Research_Results/frozen_model/fused_refined_0.5s_XGBoost.joblib` |
| Frozen on | 2026-10-05 |

Note that **0.6 and 0.4 are different parameters**: 0.6 decides which features
are kept, 0.4 decides when to predict "will interact".

## 8. A note on PR-AUC

This project defines PR-AUC as the **trapezoidal area under the
precision-recall curve** — `sklearn.metrics.auc(recall, precision)` — which is
what the original research scripts computed and what the value 0.2890 refers
to. `average_precision_score` is a different estimator of the same quantity
and returns 0.2892 on identical probabilities. The project's own definition is
used consistently in the report, the presentation, the demonstration and all
source code.

## 9. Verification summary

- The frozen Lobby 2 evaluation was **reproduced**, not restated: all five
  metrics and all four confusion cells match the reference exactly.
- Per-row probabilities agree with the frozen record to within
  **6.42 × 10⁻⁸** (and 2.976 × 10⁻⁸ in the original Phase 3 environment).
  This is floating-point-level agreement — **not** bit-for-bit identical
  reproduction, and it is not described as such anywhere.
- All 1,200 bundled sample decisions are identical to the frozen decisions.
- SHA-256 digests of six protected research artifacts were taken before and
  after every test run and are **unchanged**.

- The orientation-pruning threshold was re-examined under a Lobby-1-only
  protocol (Phase 8): 250/250 fits succeeded, no Lobby 2 label, prediction or
  metric was read during selection, and the rebuilt feature windows were
  **bit-identical** (max difference 0.0) to the cached frozen windows. No new
  candidate was created and no further Lobby 2 pass was run.

`FINAL_PROJECT_AUDIT.md` gives the full record, with a status for each item.
