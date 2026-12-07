# Cross-Location Generalization of Human-Robot Interaction Intent Prediction

B.Tech research project, Department of Robotics and Artificial Intelligence,
Amrita School of Engineering, Amrita Vishwa Vidyapeetham, Bengaluru.

A model is trained on skeleton and robot-state features from one building
lobby and scored **once** on a second, physically different lobby, to measure
what actually survives a change of deployment site.

---

## Headline result

The frozen model, evaluated on the held-out Lobby 2 deployment (55,042
windows, scored in a single pass):

| Metric | Value |
|---|---:|
| F1 | 0.3371 |
| Precision | 0.3135 |
| Recall | 0.3645 |
| PR-AUC | 0.2890 |
| ROC-AUC | 0.8801 |

Confusion matrix: TN 50,252 · FP 2,126 · FN 1,693 · TP 971.

PR-AUC here means the trapezoidal area under the precision-recall curve,
`sklearn.metrics.auc(recall, precision)`. scikit-learn's
`average_precision_score` is a different estimator of the same quantity and
returns 0.2892 on the identical probabilities.

### Frozen configuration

| Item | Value |
|---|---|
| Dataset | PAR-D / Shutter Interaction Dataset, two lobby deployments |
| Protocol | Lobby 1 train and validate; Lobby 2 held out, scored once |
| Target | `future_interaction` |
| Features | `fused_refined`, 351 base features |
| Temporal representation | mean + std + delta → 1,053 inputs |
| Observation window | 0.5 s |
| Classifier | XGBoost — 100 estimators, max_depth 6, lr 0.1, logloss, seed 42 |
| `scale_pos_weight` | 34.2475 |
| Orientation-pruning threshold | 0.6 |
| Classification threshold | 0.4 |
| Frozen on | 2026-10-05 |

Splitting is at session level, never at row level, so windows from one
recording cannot straddle the train and test sides.

---

## Honest limitations

These are stated the same way in the paper, the report, the presentation and
the demonstration, and they are not incidental — read them before quoting any
number above.

1. **The 0.6 orientation-pruning threshold was chosen after Lobby 2 had
   already been examined** during an earlier exploratory stage. It is
   therefore wrong to say Lobby 2 was untouched during model selection; the
   reported figures are plausible but slightly optimistic, with the likely
   inflation bounded at roughly one F1 point.
2. **A leakage-controlled re-run (Phase 8)** of that one decision — ten
   candidate thresholds × five seeds × five folds, Lobby 1 only, 250
   cross-validation fits — found 0.6 never significantly worse than any
   alternative after Holm correction, and thresholds from 0.4 upward
   statistically indistinguishable from each other. This **corroborates** the
   frozen choice; it does **not** eliminate the original bias. 0.6 was not the
   argmax (0.5 was, by 0.0016 F1, 24× smaller than the fold-to-fold noise),
   and three different thresholds win across the five seeds.
3. **The pruning criterion itself is not independent of Lobby 2.**
   `lobby_shift` is the standardized mean difference of a feature's
   distribution *between* the two lobbies, so it uses Lobby 2 distribution
   information by construction. Phase 8 controlled the threshold value, not
   the statistic.
4. **The reproduction is not bit-for-bit.** Metrics and the confusion matrix
   match exactly; per-row probabilities differ by at most 2.976 × 10⁻⁸ in the
   original environment and 6.42 × 10⁻⁸ on Windows with newer libraries. It
   scored cached 1,053-dimensional features, not a full raw-data-to-prediction
   rebuild.
5. **`future_interaction` is an observable dataset label** and a proxy for
   upcoming interaction. It is not a measurement of human psychological
   intent.
6. **No physical robot, camera or live sensor was used at any point.** The
   demonstration replays stored dataset samples offline.
7. **The 0.2716 ms inference figure is model compute only**, on one machine,
   not end-to-end robot system latency.

---

## Repository layout

```
README.md                         this file
requirements.txt                  research pipeline dependencies
.gitignore

src/                              research pipeline
  load_data.py                    loading and 5 Hz resampling
  features.py                     feature construction
  split.py                        session-level splitting
  windows.py                      windowing
  build_temporal.py               mean/std/delta aggregation
  build_temporal_v2.py
  train.py                        model fitting
  evaluate.py                     evaluation (superseded mean-only pipeline)
  run_all.py                      pipeline driver (same caveat)
  run_frozen_evaluation.py        reproduces the frozen Lobby 2 result
  lobby1_only_pruning_sweep.py    Phase 8 Lobby-1-only threshold sweep
  analyze_lobby1_pruning_sweep.py Phase 8 statistics
  evaluate_lobby1_selected_candidate.py   written, deliberately never run
  make_final_plots.py
  make_fig7_timeline.py

demo/                             Streamlit demonstration, six tabs
  app.py, config.py, prediction.py, visualization.py, glossary.py, ...
  data/                           7.8 MB sample bundle (committed)
  assets/                         illustrations and screenshots
  test_demo.py                    58-check verification suite

paper/                            IEEE conference paper
  ieee_paper.pdf / .docx / .tex
  paper_content.py                single source of truth for the text
  build_paper.py                  renders .tex and .docx together
  make_paper_figures.py           figures at true IEEE column geometry
  figures/

presentation/                     end-semester review deck
  FINAL_REVIEW_PRESENTATION.pptx / .pdf
  make_presentation.py, make_figures.py, make_phase8_figures.py
  figures/

report/                           full project report
  FINAL_PROJECT_REPORT.pdf / .docx / .md
  build_report_docx.py

outputs/                          recorded results
  final_frozen_config.json        the frozen configuration record
  lobby2_test_predictions.csv     frozen per-row predictions
  models_full45/                  the frozen model (370 KB)
  plots/, plots_final/
  ... metrics, ablations, latency, feature importances, splits

outputs_lobby1_pruning_sweep/     Phase 8 raw sweep output
historical_experiment_archive/    phase 2, 3 and 8 archives and scripts
data/README.md                    where the large files are
docs/                             status, changelog, inventory, audit, handover
```

Paths in `outputs/` and `historical_experiment_archive/` are kept exactly as
the original project had them, so `demo/config.py` resolves every artifact
without a single code change.

Superseded experiment runs (`outputs/archive_*`, the other 44 grid models,
the `models/` and `models_temporal/` folders — about 242 MB) were left out of
this copy. They remain in the original project directory.

---

## Running the demonstration

```powershell
cd demo
python -m venv .venv-demo
.\.venv-demo\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

It opens at `http://localhost:8501`. The app is read-only: it never writes
into `outputs/` or `historical_experiment_archive/`.

To check the installation:

```powershell
python test_demo.py
```

## Reproducing the frozen evaluation

This needs the 314 MB Lobby 2 cached parquet, which is not in the repository —
see [data/README.md](data/README.md).

```powershell
python src/run_frozen_evaluation.py
```

## Rebuilding the documents

```powershell
python paper/build_paper.py
python report/build_report_docx.py
python presentation/make_presentation.py
```

`ieee_paper.tex` has **not** been compiled — there is no LaTeX toolchain on
the development machine, so it passes structural validation only. Upload it to
Overleaf together with `paper/figures/`, set the compiler to pdfLaTeX, and
expect to fix something small on the first run.

---

## Data

The dataset files exceed GitHub's 100 MB per-file limit and are excluded. See
[data/README.md](data/README.md) for the full list, where they are, and what
does and does not work without them.
