# PROJECT MASTER STATUS

**Project:** Cross-Location Generalization of Human-Robot Interaction Intent Prediction
**Main directory:** `C:\Users\kagga\OneDrive\Documents\Desktop\ML`
**Verification directory:** `C:\Users\kagga\OneDrive\Documents\Desktop\ML-PathA-Verification`
**Last updated:** 2026-11-18 (Phase 8 added; demo made faculty-ready; usability pass and illustrations)

Status vocabulary: **VERIFIED** (tested and confirmed) · **COMPLETED BUT NOT
FULLY TESTED** · **PENDING** · **BLOCKED**.

---

## 1. Phase status

| Phase | Description | Status |
|---|---|---|
| 1 | Historical experiment backup | **VERIFIED** |
| 2 | Feature recovery (351 names, 1,053 interface) | **VERIFIED** |
| 3 | Frozen model evaluation and reproduction | **VERIFIED** |
| 4 | Working demonstration (Streamlit) | **VERIFIED** |
| 5 | Final academic report | **VERIFIED** |
| 6 | Final end-semester presentation | **VERIFIED** |
| 7 | Final testing and submission audit | **VERIFIED** |
| 8 | Lobby-1-only pruning-threshold selection-bias investigation | **VERIFIED** |
| 9 | Faculty-ready demo restructure and final consistency pass | **VERIFIED** |
| 10 | Demo usability pass, plain-language glossary and SVG illustrations | **VERIFIED** |
| 11 | Global semantic colour system across the demonstration | **VERIFIED** |
| 12 | IEEE conference paper (LaTeX + Word) | **COMPLETED BUT NOT FULLY TESTED** |
| 13 | Paper restyled to the reference template; deck slides de-densified | **VERIFIED** |

---

## 2. Frozen research configuration (unchanged)

| Item | Value |
|---|---|
| Dataset | PAR-D / Shutter Interaction Dataset, two lobby deployments |
| Protocol | Lobby 1 train + validation; Lobby 2 held out, scored once |
| Target | `future_interaction` (observable dataset label, proxy for upcoming interaction) |
| Feature group | `fused_refined`, 351 base features |
| Temporal representation | mean + std + delta → 1,053 inputs |
| Observation window | 0.5 s |
| Classifier | XGBoost — 100 estimators, max_depth 6, lr 0.1, logloss, seed 42 |
| `scale_pos_weight` | 34.2475 (train-fold class ratio) |
| Orientation-pruning threshold | 0.6 |
| Classification threshold | 0.4 |
| Model file | `outputs\models_full45\fused_refined_0.5s_XGBoost.joblib` (Candidate B) |
| Frozen on | 2026-10-05 |

### Verified Lobby 2 results — reproduced, not restated

| Metric | Reference | Reproduced (2026-11-18, Windows) | Match |
|---|---:|---:|---|
| F1 | 0.3371 | 0.3371 | yes |
| Precision | 0.3135 | 0.3135 | yes |
| Recall | 0.3645 | 0.3645 | yes |
| PR-AUC | 0.2890 | 0.2890 | yes |
| ROC-AUC | 0.8801 | 0.8801 | yes |
| TN / FP / FN / TP | 50,252 / 2,126 / 1,693 / 971 | identical | yes |
| Total samples | 55,042 | 55,042 | yes |

Nothing in the frozen configuration, thresholds, feature names, splits or
reference results was changed at any point in Phases 4–7.

---

## 3. Deliverables

| Deliverable | Location | Status |
|---|---|---|
| Demonstration application | `demo\` | **VERIFIED** — restructured into a six-stage faculty journey; launched from both the development and submission directories, all six tabs driven in a browser, 58/58 (dev) and 57/57 (submission) checks pass |
| Demo verification suite | `demo\test_demo.py`, `demo\test_results.json` | **VERIFIED** |
| Demo screenshots (real) | `demo\assets\screenshots\` | **VERIFIED** |
| Final report (Markdown) | `FINAL_REPORT\FINAL_PROJECT_REPORT.md` | **VERIFIED** |
| Final report (Word) | `FINAL_REPORT\FINAL_PROJECT_REPORT.docx` | **VERIFIED** — 35 pages, 10,172 words |
| Final report (PDF) | `FINAL_REPORT\FINAL_PROJECT_REPORT.pdf` | **VERIFIED** — exported via Word |
| Final presentation | `FINAL_PRESENTATION\FINAL_REVIEW_PRESENTATION.pptx` | **VERIFIED** — 15 slides, every slide rendered and inspected |
| Presentation PDF | `FINAL_PRESENTATION\FINAL_REVIEW_PRESENTATION.pdf` | **VERIFIED** |
| Presentation figures | `FINAL_PRESENTATION\figures\` | **VERIFIED** — generated from project result files |
| Submission folder | `FINAL_SUBMISSION\` | **VERIFIED** |
| Final audit | `FINAL_SUBMISSION\FINAL_PROJECT_AUDIT.md` | **VERIFIED** |
| Phase 8 experiment + archive | `historical_experiment_archive\phase8_lobby1_only_pruning_sweep\` | **VERIFIED** — 250/250 runs, 0 failures |
| Phase 8 findings report | `historical_experiment_archive\phase8_lobby1_only_pruning_sweep\README.md` | **VERIFIED** |
| Final handover | `FINAL_SUBMISSION\FINAL_HANDOVER.md` | **VERIFIED** |

---

## 4. Standing research-integrity disclosures

These appear in the report (Section 21.1), the presentation (slide 13) and the
demonstration (Limitations tab), worded consistently.

1. **The orientation-pruning threshold of 0.6 was selected after Lobby 2 had
   already been examined** during an earlier exploratory stage. It is
   therefore **incorrect to claim Lobby 2 was never examined during model
   selection**; the reported figures are a plausible but slightly optimistic
   estimate. The pruning sweep bounds the likely inflation at roughly one F1
   point.
   **Phase 8 update (2026-11-18):** a leakage-controlled re-run of this one
   decision — 10 thresholds x 5 seeds x 5 folds, Lobby 1 only — finds 0.6
   never significantly worse than any alternative (all nine Holm-corrected
   paired tests non-significant, every 95 % CI crossing zero), significantly
   better than aggressive pruning, 2nd of 10 on the pre-registered selector
   and 1st of 10 at the frozen 0.4 operating point. It was **not** the argmax
   (0.5 was, by 0.0016 F1 — 24x smaller than the fold-to-fold noise), and
   three different thresholds win across the five seeds. **This corroborates
   the frozen choice but does NOT eliminate the historical bias**, and
   `lobby_shift` is itself a Lobby-1-vs-Lobby-2 statistic, so only the
   threshold value was leakage-controlled, not the criterion.
2. **The Phase 3 reproduction scored cached 1,053-dimensional features.** It
   was not a complete raw-data-to-prediction reconstruction. Metrics and the
   confusion matrix matched exactly; per-row probabilities differed by at most
   ≈ 2.976 × 10⁻⁸ (Phase 3 environment) and 6.42 × 10⁻⁸ (demo environment).
   **This is not bit-for-bit identical reproduction and is never described as
   such.**
3. **`future_interaction` is an observable dataset label** and a proxy for
   upcoming interaction — not a measurement of human psychological intent.
4. **No physical robot and no real-time camera or sensing** were used at any
   point. The demonstration is an offline replay of stored dataset samples.
5. **The 0.2716 ms inference figure is model compute only**, not end-to-end
   robot system latency.
6. **The five-seed robustness check ran on Lobby 1 cross-validation**, not on
   Lobby 2. Lobby 2 was scored exactly once with the single seed-42 model.

---

## 5. Environments

| Environment | Purpose | Key versions |
|---|---|---|
| `.venv` | Existing research environment — **not modified** | Python 3.14.6, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.0 |
| `demo\.venv-demo` | Isolated demonstration environment (new) | Python 3.13.13, Streamlit 1.67.0, scikit-learn 1.9.1, XGBoost 3.4.1, Plotly 7.1.0 |
| `.venv-docs` | Document/figure build tooling (new) | Python 3.13.13, python-docx 1.2.0, python-pptx 1.0.2, matplotlib |
| Phase 3 original | Historical reproduction environment (Linux, no longer present) | Python 3.10.12, scikit-learn 1.7.2, XGBoost 3.2.0 |

The frozen metrics and confusion matrix reproduce exactly in all available
environments.

---

## 6. Known open items

| Item | Status | Note |
|---|---|---|
| Clean Lobby-1-only re-selection of the 0.6 pruning threshold | **VERIFIED (Phase 8)** | Completed 2026-11-18; 0.6 competitive, no alternative supported. Does not remove disclosure 1 |
| A pruning criterion that uses no Lobby 2 data at all | **PENDING** | `lobby_shift` is a between-lobby statistic by definition |
| PR-AUC / ROC-AUC for the Phase 8 sweep | **PENDING** | Not recorded; the pre-registered selector is F1, matching the historical protocol |
| GRU / LSTM recurrent baseline | **PENDING** | Out of this project's scope (Path A); listed as future work |
| Third deployment site / second robot platform | **PENDING** | Requires new data collection |
| Cross-hardware latency benchmark | **PENDING** | Current figure is single-machine, model compute only |
| `evaluate.py` / `run_all.py` target the superseded mean-only pipeline | **KNOWN, DOCUMENTED** | `run_frozen_evaluation.py` is the script that reproduces the frozen configuration; the older scripts were deliberately left untouched |
