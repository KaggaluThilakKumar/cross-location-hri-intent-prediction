# FINAL PROJECT AUDIT

**Project:** Cross-Location Generalization of Human-Robot Interaction Intent Prediction
**Audit date:** 2026-11-18 (updated after Phase 8)
**Scope:** Phases 4–8 (demonstration, report, presentation, submission), plus
independent re-verification of the Phase 1–3 record.

Status vocabulary, used strictly:

- **VERIFIED** — executed and confirmed in this audit.
- **COMPLETED BUT NOT FULLY TESTED** — produced and inspected, but not
  exercised by an automated test.
- **PENDING** — not done.
- **BLOCKED** — cannot be done, with the reason stated.

Nothing below is marked VERIFIED unless the test named beside it was actually
run and passed.

---

## 1. Completed deliverables

| # | Deliverable | Location | Status |
|---|---|---|---|
| 1 | Streamlit demonstration application | `03_Demo_Application/` | **VERIFIED** |
| 2 | Demo verification suite (58 checks) | `03_Demo_Application/test_demo.py` | **VERIFIED** |
| 3 | Demo documentation | `03_Demo_Application/README.md` | **VERIFIED** |
| 4 | Real screenshots of the running app | `03_Demo_Application/assets/screenshots/` | **VERIFIED** |
| 5 | Final report (Markdown, editable) | `01_Final_Report/FINAL_PROJECT_REPORT.md` | **VERIFIED** |
| 6 | Final report (Word) | `01_Final_Report/FINAL_PROJECT_REPORT.docx` | **VERIFIED** |
| 7 | Final report (PDF) | `01_Final_Report/FINAL_PROJECT_REPORT.pdf` | **VERIFIED** |
| 8 | Final presentation (PPTX) | `02_Final_Presentation/FINAL_REVIEW_PRESENTATION.pptx` | **VERIFIED** |
| 9 | Final presentation (PDF) | `02_Final_Presentation/FINAL_REVIEW_PRESENTATION.pdf` | **VERIFIED** |
| 10 | Presentation figures from real results | `02_Final_Presentation/figures/` | **VERIFIED** |
| 11 | Submission folder with manifest | `FINAL_SUBMISSION/` | **VERIFIED** |
| 12 | Progress tracking documents | `06_Documentation/PROJECT_*.md` | **VERIFIED** |
| 13 | This audit | `FINAL_PROJECT_AUDIT.md` | **VERIFIED** |
| 14 | Phase 8 — Lobby-1-only pruning sweep (250 fits) | `06_Documentation/phase8_lobby1_only_pruning_sweep/` | **VERIFIED** |
| 15 | Phase 8 findings report | `06_Documentation/PHASE8_FINDINGS_REPORT.md` | **VERIFIED** |
| 16 | Phase 8 candidate Lobby 2 evaluation | script preserved, **not run** | **PENDING (deliberate)** |

---

## 2. Important file paths

### Frozen artifacts (must not be modified)

| Artifact | Path in the main project |
|---|---|
| Frozen model (Candidate B) | `outputs\models_full45\fused_refined_0.5s_XGBoost.joblib` |
| Frozen configuration | `outputs\final_frozen_config.json` |
| Frozen predictions (55,042 rows) | `outputs\lobby2_test_predictions.csv` |
| Reconstructed 351 feature names | `historical_experiment_archive\phase2_feature_recovery\fused_refined_reconstructed.json` |
| Lobby 2 cached evaluation set | `historical_experiment_archive\cached_data\lobby2_test_fused_refined_0.5s.parquet` |
| Phase 3 reproduced predictions | `historical_experiment_archive\phase3_frozen_evaluation\run_frozen_evaluation_predictions.csv` |
| Frozen-evaluation script | `run_frozen_evaluation.py` |

### New in Phases 4–7

| Item | Path |
|---|---|
| Demonstration | `demo\` |
| Report | `FINAL_REPORT\` |
| Presentation | `FINAL_PRESENTATION\` |
| Submission builder | `build_submission.py` |
| Submission folder | `FINAL_SUBMISSION\` |
| Status / changelog / inventory | `PROJECT_MASTER_STATUS.md`, `PROJECT_CHANGELOG.md`, `PROJECT_FILE_INVENTORY.md` |

---

## 3. Technical tests performed, and their results

### 3.1 Independent reproduction of the frozen evaluation (Windows)

The frozen model was applied to the full cached Lobby 2 parquet in the
project's own environment (Python 3.14.6, scikit-learn 1.9.1, XGBoost 3.4.1 —
all newer than the original Phase 3 Linux environment).

| Check | Result | Status |
|---|---|---|
| Model loads and exposes a 1,053-column interface | `n_features_in_` = 1053, `feature_cols` = 1053 | **VERIFIED** |
| Phase-2 reconstructed names match the model's own `feature_cols` | Exact match, same order | **VERIFIED** |
| Cached parquet row order aligns with the frozen predictions | Identical row-for-row on `seq_id` and `pid` | **VERIFIED** |
| F1 = 0.3371 | 0.33709425 → 0.3371 | **VERIFIED** |
| Precision = 0.3135 | 0.31352922 → 0.3135 | **VERIFIED** |
| Recall = 0.3645 | 0.36448949 → 0.3645 | **VERIFIED** |
| PR-AUC = 0.2890 | 0.28896191 → 0.2890 | **VERIFIED** |
| ROC-AUC = 0.8801 | 0.88007115 → 0.8801 | **VERIFIED** |
| TN / FP / FN / TP = 50,252 / 2,126 / 1,693 / 971 | Identical | **VERIFIED** |
| Total samples = 55,042 | 55,042 | **VERIFIED** |
| Max per-row probability difference vs the frozen record | **6.421371 × 10⁻⁸** | **VERIFIED** |

### 3.2 Demo verification suite — 58 / 58 passed

Run: `demo\.venv-demo\Scripts\python.exe demo\test_demo.py`

| # | Required check | How it was tested | Status |
|---|---|---|---|
| 1 | Streamlit launches | Streamlit 1.67.0 and Plotly 7.1.0 import; app launched and driven in a browser | **VERIFIED** |
| 2 | Model loads | `joblib.load` + structural validation of the bundle | **VERIFIED** |
| 3 | Dataset loads | Sample bundle (1,200 × 1,056) and frozen predictions (55,042) load | **VERIFIED** |
| 4 | Correct model and feature list | `feature_group` = `fused_refined`, `window_name` = `0.5s`, `classifier_name` = `XGBoost`, 351 base / 1,053 input features, hyperparameters match the frozen config | **VERIFIED** |
| 5 | Multiple sample predictions work | 25 random samples scored; all four confusion cells observed | **VERIFIED** |
| 6 | Positive-class probability correctly extracted | Index resolved from `model.classes_` (= 1, not assumed); cross-checked against `model.predict` at p = 0.5 and against raw `predict_proba` | **VERIFIED** |
| 7 | Threshold 0.4 applied correctly | Boundary probe `[0, 0.1, 0.39999, 0.4, 0.40001, 0.5, 1.0] → [0,0,0,1,1,1,1]` — inclusive at 0.4 | **VERIFIED** |
| 8 | TP/TN/FP/FN classification correct | All four combinations correct; 1,200/1,200 live-derived cells match the frozen-derived cells; counts match `sklearn.confusion_matrix` | **VERIFIED** |
| 9 | Aggregate metrics match the frozen evaluation | All five metrics and all four confusion cells match to 4 decimal places | **VERIFIED** |
| 10 | Sample predictions match the stored frozen predictions | max 6.421371 × 10⁻⁸, mean 4.79 × 10⁻⁹, median 1.66 × 10⁻⁹; **100 % of thresholded decisions identical**; also matched against the Phase 3 record | **VERIFIED** |
| 11 | No original research file modified | SHA-256 of six protected artifacts taken before and after the run — all unchanged | **VERIFIED** |

### 3.3 Numerical probability differences (as required)

| Comparison | Max absolute difference | Decisions changed |
|---|---:|---:|
| Demo live inference vs frozen predictions (1,200 samples) | 6.421371 × 10⁻⁸ | 0 of 1,200 |
| Demo live inference vs Phase 3 predictions | 6.421371 × 10⁻⁸ | 0 |
| Full 55,042-row re-score vs frozen predictions | 6.421371 × 10⁻⁸ | 0 |
| Phase 3 (original Linux environment) vs frozen | 2.976 × 10⁻⁸ | 0 |

The difference is larger in this environment than in Phase 3 because a newer
XGBoost build is used. **This is floating-point-level agreement, not
bit-for-bit identical reproduction.**

### 3.4 Live application test

Streamlit was launched and the application driven through **all six tabs** in
a real browser. Confirmed working: model and dataset loading; sample selection
by outcome type; random sampling; probability, predicted class and
ground-truth display; correctness verdict and confusion-cell assignment;
live-versus-frozen probability comparison (observed 0.0038116612 vs
0.0038116612, difference 4.597 × 10⁻¹¹); the full 1,053-value feature
inspector with family filter and search; all five metric cards showing
"matches frozen"; and every chart rendering.

**Status: VERIFIED.**

### 3.5 Submission-copy test

The demonstration was run **from inside the submission folder** to confirm it
is self-contained.

| Check | Result | Status |
|---|---|---|
| All research artifacts resolve from `05_Research_Results/` | Model, feature list, frozen predictions, config, importance, Phase 3 predictions — all found | **VERIFIED** |
| Verification suite from the submission copy | **57 / 57 passed** (one fewer than 58: the SHA check on the 315 MB parquet, which is not shipped) | **VERIFIED** |
| SHA-256 of copied artifacts matches the originals | `18b722f0…`, `ac1f0018…`, `1cc657b1…`, `4db4e300…`, `70448209…` | **VERIFIED** |
| App launches from the submission copy | Started; all five metrics displayed "matches frozen" | **VERIFIED** |

### 3.6 Document and presentation tests

| Check | Result | Status |
|---|---|---|
| Report Markdown → Word conversion | 0 markdown-syntax leakage lines; 26 Heading-1 sections, 46 Heading-2, 34 tables | **VERIFIED** |
| Report length | 35 pages, 10,172 words (measured in Word, after the Phase 8 section was added) | **VERIFIED** |
| Report PDF export | 642 KB, exported via Word | **VERIFIED** |
| Report cross-references | Audited; seven stale section numbers corrected | **VERIFIED** |
| Presentation builds | 15 slides, 16:9 (14 + the Phase 8 slide) | **VERIFIED** |
| Every slide visually inspected | All 15 exported to PNG and reviewed; six rendering defects found across builds, fixed and re-checked | **VERIFIED** |
| Presentation PDF export | Exported via PowerPoint | **VERIFIED** |
| Presentation figures derive from result files | Every chart generated by `make_figures.py` reading `outputs/` | **VERIFIED** |

### 3.7 File-integrity audit

| File | SHA-256 (first 16) | Before = after |
|---|---|---|
| `fused_refined_0.5s_XGBoost.joblib` | `18b722f0a4a877f6…` | yes |
| `lobby2_test_predictions.csv` | `ac1f001871f58abf…` | yes |
| `final_frozen_config.json` | `1cc657b11f56e39e…` | yes |
| `fused_refined_reconstructed.json` | `4db4e3009facd20d…` | yes |
| `run_frozen_evaluation_predictions.csv` | `7044820944041b25…` | yes |
| `lobby2_test_fused_refined_0.5s.parquet` | `1b6bdb92924fd7ad…` | yes |

The first three digests **match those independently recorded in the Phase 3
report**, corroborating that record from a separate environment a fortnight
later.

`SUBMISSION_MANIFEST.json` carries a SHA-256 for every one of the files in
this submission folder.

---

## 4. Verified metrics (single source of truth)

| Metric | Value | Reproduced |
|---|---:|---|
| Positive-class F1 | 0.3371 | yes |
| Precision | 0.3135 | yes |
| Recall | 0.3645 | yes |
| PR-AUC (trapezoidal) | 0.2890 | yes |
| ROC-AUC | 0.8801 | yes |
| TN | 50,252 | yes |
| FP | 2,126 | yes |
| FN | 1,693 | yes |
| TP | 971 | yes |
| Total samples | 55,042 | yes |
| Always-positive baseline F1 | 0.0923 | yes |
| Model / baseline ratio | 3.65× | yes |
| 5-seed Lobby-1 CV F1 (p = 0.4) | 0.3983 ± 0.0122 | from `seed_robustness_results_p04.csv` |
| Model-compute inference | 0.2716 ms (± 0.0978, 500 reps) | historical benchmark |

These values are identical in the report, the presentation, the demonstration
and this audit.

### A discrepancy investigated and resolved — no result was changed

A first verification pass computed PR-AUC with `average_precision_score` and
obtained 0.28918 (→ 0.2892) against the reference 0.2890. Rather than adjust
anything, the original scripts were traced:
`historical_experiment_archive\scripts\final_lobby2_eval.py` (lines 30–31) and
`run_frozen_evaluation.py` (lines 154–155) both compute
`auc(recall, precision)` — the trapezoidal area under the PR curve — which
gives 0.28896 (→ 0.2890).

**The reference value is correct under the project's own definition.** The
trapezoidal definition is now used consistently everywhere, and the difference
between the two estimators is documented in the report (Section 13), the demo
and this audit. No reference result, threshold, feature name or split was
altered at any point.

---

## 5. Remaining limitations

### 5.0 Phase 8 — the leakage-controlled re-run of the pruning decision

**Status: VERIFIED.** 250/250 fits succeeded, 0 failures, 0 NaN values; every
aggregate independently recomputed from the raw per-fold table (max difference
0.0 against the sweep's own summary).

| Check | Result | Status |
|---|---|---|
| Feature rebuild matches the cached frozen windows | 52,587 rows, identical labels, **max abs difference 0.0** across the 1,053 frozen columns | **VERIFIED** |
| `shift <= 0.6` reproduces the frozen 351 names | exact match, same order | **VERIFIED** |
| No Lobby 2 label, prediction or metric read during selection | source audit of every data read | **VERIFIED** |
| Session-level folds, existing seed set | `KFold(5, shuffle, random_state=seed)` over sorted `seq_id`; seeds 42/123/2024/3407/9999 | **VERIFIED** |
| Same architecture and hyperparameters as the frozen run | XGBoost 100/6/0.1/logloss, `scale_pos_weight` per fold | **VERIFIED** |
| Completeness | 10 thresholds × 5 seeds × 5 folds = 250 rows, 50 cells | **VERIFIED** |

**Result.** Across-seed mean CV F1 @ p=0.5 places 0.6 **2nd of 10** (0.3880 vs
0.5's 0.3896); at the frozen p=0.4 operating point 0.6 is **1st of 10**
(0.3925). Paired tests on 25 matched (seed, fold) pairs with Holm correction:
**no alternative from 0.4 upward differs significantly from 0.6** (every 95 %
CI crosses zero; largest |*d*_z| = 0.33). Thresholds 0.3 and 0.2 are
significantly **worse** (*d*_z = −1.09 and −2.04; *p*_Holm = 0.0001 and
<0.0001). Fold-to-fold SD (0.0874) is **24.4×** the top-4 spread (0.0036);
three different thresholds win across seeds; Kendall's *W* = 0.5985.

**Conclusion A, qualified by C:** 0.6 is consistently competitive with the
best Lobby-1-only alternatives, and thresholds from 0.4 upward are
statistically and practically indistinguishable. 0.6 was **not** the argmax of
the pre-registered rule.

**No new candidate was created and no further Lobby 2 evaluation was run** —
no alternative is supported, and a third scored pass over the held-out
location to chase a 0.0016 F1 difference would be unjustified. The script is
preserved for deliberate future use.

**This does not eliminate the historical bias** (Section 5.1), and
`lobby_shift` is itself a Lobby-1-vs-Lobby-2 statistic, so only the threshold
*value* was leakage-controlled, not the criterion.

### 5.1 Disclosed methodological limitation

**The orientation-pruning threshold of 0.6 was selected after Lobby 2 had
already been examined** during an earlier exploratory stage. The selection
protocol was later re-run on Lobby 1 only and checked the neighbours of 0.6
(0.0 / 0.4 / 0.8, scoring 0.3822 / 0.3835 / 0.3798 in Lobby-1-only CV), but
**no surviving record independently re-selects 0.6 itself using Lobby 1
alone.**

Consequently:

- It would be **incorrect** to claim Lobby 2 was never examined during model
  selection. It was examined twice — once in the earlier exploratory stage,
  and once for the final evaluation after freezing.
- The reported figures are a **plausible but slightly optimistic** estimate of
  clean cross-location performance.
- The pruning sweep bounds the likely inflation at roughly **one F1 point**
  (0.2747 / 0.2845 / 0.2835 across the three settings) — material at this
  scale, but not the difference between a transferable and a non-transferable
  model. The ROC-AUC and PR-AUC conclusions are not overturned by an effect of
  that size.

Every other frozen decision — feature group, observation window, classifier,
hyperparameters, decision threshold, seed — is documented as having been made
on Lobby 1 only.

### 5.2 Reproducibility limitation

The Phase 3 frozen evaluation reproduced predictions **from cached
1,053-dimensional feature inputs**. It was **not** a complete raw-data-to-
prediction reconstruction; the temporal-window feature-building stage was not
re-executed from the raw dataset. Within that scope every metric and every
confusion-matrix cell matched exactly, and probabilities agreed to
≈ 2.976 × 10⁻⁸ (Phase 3) / 6.42 × 10⁻⁸ (this audit). **Not bit-for-bit
identical.**

### 5.3 Other limitations

| # | Limitation |
|---|---|
| 1 | Two deployments only; generalization to a third site is not demonstrated. |
| 2 | Same robot platform in both lobbies, so robot identity and location are confounded. |
| 3 | Location-held-out but **not** subject-disjoint — PAR-D has no reliable persistent person identifier. |
| 4 | `future_interaction` is a proxy label, not a measurement of psychological intent. |
| 5 | Severe class imbalance (4.84 % positive) bounds achievable precision. |
| 6 | No GRU/LSTM recurrent baseline within this project's scope. |
| 7 | Latency measured on one machine, and measures model compute only — not end-to-end robot latency. |
| 8 | No physical robot and no real-time sensing at any point. |
| 9 | The demo's 1,200-sample bundle is stratified across confusion cells and is therefore deliberately unrepresentative of the true class balance; it is used only for inspection, never for aggregate reporting. |
| 10 | `evaluate.py` / `run_all.py` implement the **superseded** mean-only pipeline. `run_frozen_evaluation.py` is the script that reproduces the frozen configuration. Left untouched on purpose. |

---

## 6. Reproduction instructions

### Reproduce the frozen evaluation

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML"; .\.venv\Scripts\python.exe run_frozen_evaluation.py
```

Requires `historical_experiment_archive\cached_data\lobby2_test_fused_refined_0.5s.parquet`
(315 MB, present in the main project directory, not in this submission folder).

### Run the demonstration from this submission folder

```powershell
cd "FINAL_SUBMISSION\03_Demo_Application"; py -3.13 -m venv .venv-demo
```

```powershell
.\.venv-demo\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv-demo\Scripts\python.exe -m streamlit run app.py
```

### Run the verification suite

```powershell
.\.venv-demo\Scripts\python.exe test_demo.py
```

Expect 57/57 from this folder, 58/58 from the full project directory.

### Rebuild the report and presentation

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML\FINAL_REPORT"; ..\.venv-docs\Scripts\python.exe build_report_docx.py
```

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML\FINAL_PRESENTATION"; ..\.venv-docs\Scripts\python.exe make_figures.py; ..\.venv-docs\Scripts\python.exe make_presentation.py
```

### Rebuild this submission folder

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML"; .\.venv-docs\Scripts\python.exe build_submission.py
```

---

## 7. Unresolved issues

| # | Issue | Status | Note |
|---|---|---|---|
| 1 | 0.6 pruning threshold not independently re-selected on Lobby 1 | **ADDRESSED, NOT RESOLVED (Phase 8)** | The leakage-controlled re-run (§5.0) finds 0.6 competitive and never significantly worse, but it was not the argmax, and the historical bias in §5.1 stands. |
| 1b | A pruning criterion that uses no Lobby 2 data at all | **PENDING** | `lobby_shift` is a between-lobby statistic by definition; a Lobby-1-only criterion would be needed. |
| 1c | PR-AUC / ROC-AUC for the Phase 8 sweep | **PENDING** | Not recorded. The pre-registered selector is F1, matching the historical protocol; adding them needs all 250 fits re-run. No such figure is reported anywhere. |
| 2 | No raw-data-to-prediction reconstruction | **PENDING** | Would require re-executing `build_temporal_v2.py` from `cleaned_data.parquet`. Scope boundary, disclosed in §5.2. |
| 3 | GRU/LSTM recurrent baseline | **PENDING** | Out of scope (Path A). |
| 4 | Third deployment site / second robot platform | **BLOCKED** | Requires new data collection; no such data exists. |
| 5 | Subject-disjoint evaluation | **BLOCKED** | PAR-D provides no reliable persistent person identifier. |
| 6 | Cross-hardware latency benchmark | **PENDING** | Current figure is single-machine, model compute only. |
| 7 | The brief refers to `ML_First_Review_Progress_10_Slides2.pptx` | **RESOLVED** | No file of that name exists. The approved 22-slide deck `First-Review-Output\PATH_A_FIRST_REVIEW_PRESENTATION_FINAL_v2.pptx` was used as the reference instead. |
| 8 | An unverifiable citation in the earlier progress deck | **RESOLVED** | "Lorenzo-Louis et al." could not be located in two independent verification passes and has been **removed** from the final reference list rather than carried forward. |
| 9 | Model provenance gap flagged at First Review | **RESOLVED** | Candidate B (`outputs\models_full45\…`, SHA-256 `18b722f0…`) confirmed as the model behind the frozen evaluation, and reconfirmed in this audit. |

---

## 8. Audit conclusion

Every deliverable required for submission exists, and every item marked
VERIFIED above was tested rather than assumed. The frozen research result was
reproduced independently in a newer environment and on a different operating
system from the one that produced it, matching all five metrics and all four
confusion-matrix cells exactly. No research artifact was modified: six
SHA-256 digests were taken before and after every test run and are unchanged,
and three of them match digests recorded independently two weeks earlier.

The project's one substantive methodological limitation — that Lobby 2 was
examined when the orientation-pruning threshold was chosen — is disclosed in
the report, the presentation, the demonstration and this audit, with its
likely magnitude quantified rather than left vague.

**No result in this project was adjusted, rounded differently, or
reinterpreted to make anything match.** The one apparent discrepancy
encountered during the audit (PR-AUC) was traced to a difference between two
estimators of the same quantity, resolved in favour of the project's own
long-standing definition, and documented.
