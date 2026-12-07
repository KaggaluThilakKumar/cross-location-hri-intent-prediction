# PROJECT CHANGELOG

Chronological record of what was inspected, built, tested and found.
Earlier phases are summarised from their own reports; Phases 4–7 are recorded
in full here.

---

## Phases 1–3 (2026-11-04 → 2026-11-05) — summary

| Phase | Outcome |
|---|---|
| 1 — Historical experiment backup | Scripts, cached data, results and a unique ablation model copied from a temporary Linux bridge into `historical_experiment_archive\`, each verified byte-identical by SHA-256. A full project status audit was written. |
| 2 — Feature recovery | The original 384-feature set was investigated; 33 orientation-style features identified as dropped at the 0.6 threshold; the 351 retained names reconstructed and validated against the frozen model's own stored `feature_cols`. |
| 3 — Frozen model evaluation | Candidate B identified as the model behind the frozen evaluation; `run_frozen_evaluation.py` written; predictions reproduced from cached features; all five metrics and all four confusion cells matched exactly. |

Detailed records: `ML-PathA-Verification\PATH_A_*.md`.

---

## Phase 4 — Working demonstration (2026-11-18)

### Inspected

- Full project tree, `outputs\`, `historical_experiment_archive\` and the
  verification directory.
- `PATH_A_PROJECT_STATUS_AUDIT.md`, `PATH_A_PHASE3_EVALUATION_REPORT.md`,
  `historical_experiment_archive\README.md`.
- `outputs\final_frozen_config.json`, `features.py`, `run_frozen_evaluation.py`.
- The frozen model artifact's internal structure (`joblib` bundle: `model`,
  `feature_cols`, `window_name`, `classifier_name`, `feature_group`).
- All existing `.pptx` files, including the 22-slide First Review deck.
- Available Python environments.

### Findings during inspection

1. **The demonstration did not exist.** Confirmed: no `demo`, `app.py`,
   `streamlit`, `gradio` or notebook files anywhere in the project.
2. **No progress-tracking files existed.** `PROJECT_MASTER_STATUS.md`,
   `PROJECT_CHANGELOG.md` and `PROJECT_FILE_INVENTORY.md` were absent and have
   now been created.
3. **The deck named in the brief does not exist.** The brief refers to
   `ML_First_Review_Progress_10_Slides2.pptx`; no such file is present. The
   actual approved First Review deck is
   `First-Review-Output\PATH_A_FIRST_REVIEW_PRESENTATION_FINAL_v2.pptx`
   (22 slides), which was used as the reference instead.
4. **A PR-AUC definition discrepancy was investigated and resolved — no error
   in the research results.** A first verification pass computed PR-AUC with
   `average_precision_score`, giving 0.28918 (→ 0.2892) against the reference
   0.2890. Tracing `historical_experiment_archive\scripts\final_lobby2_eval.py`
   and `run_frozen_evaluation.py` showed both compute PR-AUC as
   `auc(recall, precision)` — the trapezoidal area under the PR curve — which
   gives 0.28896 (→ 0.2890). **The reference value is correct under the
   project's own definition.** The trapezoidal definition is now used in the
   demo, the report and all new code, and the distinction is documented. No
   reference result was altered.
5. **The frozen evaluation reproduces exactly on Windows.** Running the frozen
   model against the cached Lobby 2 parquet in the project's `.venv`
   (scikit-learn 1.9.1, XGBoost 3.4.1 — newer than the Phase 3 Linux
   environment) returned all five metrics and all four confusion cells
   identical to the reference, with a maximum per-row probability difference
   of 6.42 × 10⁻⁸.
6. **SHA-256 digests match the Phase 3 report** for the model
   (`18b722f0…`), the frozen predictions (`ac1f0018…`) and the frozen config
   (`1cc657b1…`), independently corroborating that record.

### Implemented

A modular Streamlit application in `demo\`:

| File | Purpose |
|---|---|
| `config.py` | Paths, frozen constants, standing disclosures |
| `model_loader.py` | Model loading, feature-interface validation, positive-class resolution |
| `prediction.py` | Scoring, confusion cells, metric definitions (trapezoidal PR-AUC) |
| `visualization.py` | Plotly figures |
| `feature_semantics.py` | Naming-convention grouping of the 351 base features |
| `prepare_demo_data.py` | Builds the demo's own small data bundle |
| `app.py` | Six-tab application |
| `test_demo.py` | 58-check verification suite |
| `README.md`, `requirements.txt`, `.streamlit\config.toml` | Documentation, pinned deps, fixed light theme |

An isolated environment `demo\.venv-demo` was created (Python 3.13.13). **The
existing research environment `.venv` was not modified, upgraded or used to
run the demo.**

### Files created

```
demo\config.py                      demo\model_loader.py
demo\prediction.py                  demo\visualization.py
demo\feature_semantics.py           demo\prepare_demo_data.py
demo\app.py                         demo\test_demo.py
demo\README.md                      demo\requirements.txt
demo\.streamlit\config.toml         demo\test_results.json
demo\data\lobby2_demo_samples.parquet         (7.3 MB, 1,200 real samples)
demo\data\lobby2_demo_samples_meta.json
demo\data\lobby2_frozen_predictions.parquet   (0.9 MB, all 55,042 rows)
demo\assets\screenshots\01..06*.jpg           (6 real screenshots)
demo\.venv-demo\                              (isolated environment)
```

### Files modified

None outside `demo\`. No research artifact was written to at any point.

### Tests executed and results

**Data preparation** (`prepare_demo_data.py`) — refuses to write unless the
aggregate metrics reproduce the frozen reference. It wrote successfully:

- All five metrics and all four confusion cells: MATCH.
- Row-order alignment between the cached parquet and the frozen predictions:
  VERIFIED.
- Live re-scoring of 1,200 sampled rows: max |live − frozen| = 6.42 × 10⁻⁸,
  mean 4.79 × 10⁻⁹, decision agreement 100.0000 %.

**Verification suite** (`test_demo.py`) — **58 / 58 checks passed.** Covers
all eleven required areas, including positive-class resolution from
`model.classes_`, threshold behaviour at the 0.4 boundary, TP/TN/FP/FN
assignment against `sklearn.confusion_matrix`, live-versus-frozen and
live-versus-Phase-3 probability agreement, and SHA-256 integrity of six
protected artifacts before and after the run (all unchanged).

**Live application test** — Streamlit was launched and the application was
driven through all six tabs in a real browser. Observed working: model load,
dataset load, sample selection by outcome type, random sampling, probability
and class display, ground-truth comparison, correctness verdict, confusion-cell
assignment, live-versus-frozen probability comparison (e.g. 0.0038116612 vs
0.0038116612, difference 4.597 × 10⁻¹¹), the full 1,053-value feature
inspector, all five metric cards showing “matches frozen”, and every chart.

### Issues encountered and fixed

1. **`StreamlitDuplicateElementId`** — the confusion matrix is rendered on two
   tabs with identical parameters, which Streamlit rejects. Fixed by giving
   every `st.plotly_chart` call an explicit `key=`. Verified fixed by
   re-running the app.
2. **Theme inconsistency** — the app followed the operating-system theme, so
   screenshots were not reproducible. Fixed with a committed
   `.streamlit\config.toml` pinning a light theme.

### Remaining work for this phase

None.

---

## Phase 5 — Final academic report (2026-11-18)

### Inspected

All result files under `outputs\` and
`historical_experiment_archive\results\`; the 22-slide First Review deck for
dataset statistics, verified citations and the existing disclosure wording;
`features.py` and `load_data.py` for the preprocessing and feature narrative.
No university formatting guidelines were found anywhere in the project, so
none were invented — a conventional academic structure was used.

### Implemented

`FINAL_REPORT\FINAL_PROJECT_REPORT.md` — 25 numbered sections plus a
five-part appendix, 9,046 words. `build_report_docx.py` converts it to a
formatted Word document; the PDF was exported from Word.

### Files created

```
FINAL_REPORT\FINAL_PROJECT_REPORT.md
FINAL_REPORT\FINAL_PROJECT_REPORT.docx   (32 pages, 9,046 words)
FINAL_REPORT\FINAL_PROJECT_REPORT.pdf
FINAL_REPORT\build_report_docx.py
```

### Tests executed and results

- Markdown → DOCX conversion verified programmatically: **0 markdown-syntax
  leakage lines**, 26 Heading-1 sections, 46 Heading-2 subsections, 34 tables.
- Cross-references audited and corrected (seven stale section numbers fixed).
- Every quantitative claim traced to a named source file.
- Word page/word count confirmed: 32 pages, 9,046 words.

### Issues encountered and fixed

1. **Stale cross-references** — seven “see Section N” pointers referenced
   pre-renumbering sections. All corrected.
2. **Markdown leakage in list continuations** — the converter joined
   continuation lines only at exactly three spaces of indent, splitting some
   `**bold**` spans across paragraphs. Fixed to accept any leading whitespace.
3. **Heading hierarchy** — `##` sections initially mapped to Word Heading 2,
   leaving the document with no Heading 1. Remapped so numbered sections are
   Heading 1 and Word's navigation pane and any generated table of contents
   are correct.
4. **An unverifiable citation was removed.** An entry carried in the earlier
   progress deck as “Lorenzo-Louis et al. (arXiv, Sept 2026)” could not be
   located in two independent verification passes. It has been **dropped from
   the final reference list** rather than carried forward unverified, and the
   removal is stated in the report.

### Remaining work for this phase

None.

---

## Phase 6 — Final presentation (2026-11-18)

### Inspected

The 22-slide First Review deck (used as a reference for tone, disclosure
wording and author details, not copied); the Zeroth and Final Review decks
were noted as pre-existing and were left untouched.

### Implemented

`FINAL_PRESENTATION\make_figures.py` generates eight chart images directly
from the project's result files. `make_presentation.py` builds a 14-slide
16:9 deck with native PowerPoint shapes for the pipeline diagram, real demo
screenshots, and speaker notes on every slide.

### Files created

```
FINAL_PRESENTATION\make_figures.py
FINAL_PRESENTATION\make_presentation.py
FINAL_PRESENTATION\figures\*.png                  (8 figures)
FINAL_PRESENTATION\FINAL_REVIEW_PRESENTATION.pptx (14 slides)
FINAL_PRESENTATION\FINAL_REVIEW_PRESENTATION.pdf
```

### Tests executed and results

All 14 slides were exported to PNG via PowerPoint and **visually inspected**.
Three rendering defects were found and fixed, then re-exported and re-checked.

### Issues encountered and fixed

1. **Slide 7** — the leakage-disclosure box was too short; its last line
   overflowed below the box border. Box height increased.
2. **Slide 8** — the frozen-configuration table's last row (`random_state`)
   was overlapped by the note box beneath it. Note box moved down.
3. **Slide 13** — the disclosure box clipped its heading at the top border and
   spilled a line below the bottom. Box height increased and the two columns
   beneath were moved down.
4. **Figure legends collided with data labels** in `fig_transfer_gap.png`
   (the −27.8 % callout) and `fig_temporal_ablation.png` (the 0.2878 bar
   label). Both legends moved below the axes and the y-limits raised.
5. **Table alignment** — a lone numeric value (`42`) was right-aligned in an
   otherwise left-aligned parameter table. The rule now right-aligns a column
   only when every data cell in it is numeric.

### Remaining work for this phase

None.

---

## Phase 7 — Final testing and submission audit (2026-11-18)

### Implemented

`build_submission.py` assembles `FINAL_SUBMISSION\` as a copy, writing a
`SUBMISSION_MANIFEST.json` with a SHA-256 digest of every included file.
`FINAL_SUBMISSION\FINAL_PROJECT_AUDIT.md` records every test performed and
its result, with a status for each item.

### Files created

```
build_submission.py
PROJECT_MASTER_STATUS.md
PROJECT_CHANGELOG.md
PROJECT_FILE_INVENTORY.md
FINAL_SUBMISSION\                       (01..06 + FINAL_README.md)
FINAL_SUBMISSION\FINAL_PROJECT_AUDIT.md
FINAL_SUBMISSION\SUBMISSION_MANIFEST.json
```

### Tests executed and results

See `FINAL_SUBMISSION\FINAL_PROJECT_AUDIT.md` for the full table.

### Remaining work

None within this project's scope. Open research items are listed in
`PROJECT_MASTER_STATUS.md` §6.

---

## Phase 8 — Lobby-1-only pruning-threshold selection-bias investigation (2026-11-18)

### Inspected

- `historical_experiment_archive/scripts/cv_threshold_check.py` — the exact
  historical pruning-CV protocol (5-fold `KFold` over sorted unique `seq_id`,
  XGBoost 100/6/0.1/logloss, decision probability 0.5).
- `historical_experiment_archive/scripts/run_full45.py` — how the frozen model
  was trained (192 Lobby 1 `train_seq_ids` only).
- `outputs/feature_diagnostics_v2.csv` and
  `phase2_feature_recovery/validate_fused_refined.py` — the definition of
  `lobby_shift` and the threshold-to-feature-count mapping.
- `outputs/cleaned_data.parquet` (111,161 rows; 53,709 Lobby 1).

### Key finding during inspection

**`lobby_shift` is defined as the standardized mean difference of each
feature's distribution between Lobby 1 and Lobby 2.** The pruning *criterion*
is therefore computed from Lobby 2 data by construction and cannot be made
Lobby-1-only. Only the *threshold value* — the decision originally made by
inspecting Lobby 2 F1 — can be re-selected under a leakage-controlled
protocol. This distinction is carried through every document.

### Implemented

| File | Purpose |
|---|---|
| `lobby1_only_pruning_sweep.py` | The sweep; pre-registered selection rule stated in its docstring before any result was inspected |
| `analyze_lobby1_pruning_sweep.py` | Independent statistical analysis, recomputing every aggregate from the raw per-fold table |
| `evaluate_lobby1_selected_candidate.py` | Candidate Lobby 2 evaluation — written but deliberately **not run** |
| `FINAL_PRESENTATION/make_phase8_figures.py` | Four figures |

### Tests executed and results

**Faithfulness check (before any model was fitted).** Windows rebuilt from
`cleaned_data.parquet` over the full 384-feature space, then compared against
the cached `fused_refined_0.5s_l1_window.parquet`: 52,587 = 52,587 rows,
identical labels, and **max absolute difference 0.0 across the 1,053 frozen
columns — bit-identical**. `shift <= 0.6` reproduced the frozen 351 names
exactly, in order.

**Lobby-2 isolation (source audit).** Every data read verified: feature names,
the diagnostics file (`target_corr_L1`, `lobby_shift`, `group` — no Lobby 2
target information), `cleaned_data.parquet` filtered to `source_lobby ==
"lobby_1"`, and the Lobby 1 window cache. No read of
`lobby2_test_predictions.csv`, no `test_seq_ids`, no Lobby 2 metrics.

**Stage A** (pre-registered selector, seed 42): 50 fits, 11.1 min. Argmax 0.5
(0.3891); 0.6 ranked 4th (0.3865), gap 0.0026.

**Stage B** (all five seeds 42/123/2024/3407/9999): **250 fits, 57.6 min, 0
failed runs, 0 NaN values.** Across-seed means put 0.6 **2nd of 10** (0.3880)
behind 0.5 (0.3896), and **1st of 10** at the frozen 0.4 operating point
(0.3925).

**Independent verification.** All 250 rows present, 50 cells complete, summary
statistics recomputed from the raw fold table with max difference 0.0.

**Statistical analysis.** Paired *t*-tests and Wilcoxon signed-rank tests on
25 matched (seed, fold) pairs with Holm-Bonferroni correction across nine
comparisons. No alternative from 0.4 upward differs from 0.6 (all *p*_Holm =
0.52–1.00, all 95 % CIs crossing zero, largest |*d*_z| = 0.33). Thresholds 0.3
(*d*_z = −1.09, *p*_Holm = 0.0001) and 0.2 (*d*_z = −2.04, *p*_Holm < 0.0001)
are significantly **worse** than 0.6. Fold-to-fold SD 0.0874 is 24.4× the
top-4 spread of 0.0036; three different thresholds win across seeds;
Kendall's *W* = 0.599.

**Frozen-artifact integrity.** Five SHA-256 digests re-checked after the
sweep — `18b722f0…`, `ac1f0018…`, `1cc657b1…`, `4db4e300…`, `70448209…` — all
unchanged.

### Conclusion

**A, qualified by C:** threshold 0.6 is consistently competitive with the best
Lobby-1-only alternatives, and every threshold from 0.4 upward is
statistically and practically indistinguishable. 0.6 was **not** the argmax of
the pre-registered rule (0.5 was, by 0.0016 F1), but that margin is 24× below
the noise and the argmax is unstable across seeds.

**No new candidate was created and no further Lobby 2 evaluation was run**,
because no alternative is supported and spending a third scored pass over the
held-out location to chase a difference indistinguishable from zero would be
unjustified. The evaluation script is preserved for deliberate future use.

**This does not eliminate the historical selection bias** and is nowhere
claimed to.

### Issues encountered and fixed

1. **Analysis script syntax error** — `cmp.mean_diff_vs_0.6` is invalid
   attribute access because the column name contains a dot. Columns renamed to
   `mean_diff_vs_ref` / `wins_vs_ref`.
2. **Slide 14 overflow** — the fifth bullet was clipped behind the conclusion
   box; bullet text shortened and font reduced. Re-exported and re-checked.
3. **Incorrect subscript** — Cohen's *d*z was rendered with a subscript "2";
   corrected to `dz`.
4. **Stale future-work item** — both the report and slide 15 listed "clean
   re-selection of the pruning threshold" as outstanding. Replaced with the
   deeper open problem: a pruning criterion that uses no Lobby 2 data at all.

### Files created

```
lobby1_only_pruning_sweep.py
analyze_lobby1_pruning_sweep.py
evaluate_lobby1_selected_candidate.py          (not run)
outputs_lobby1_pruning_sweep/                  (working outputs + stage A copy)
historical_experiment_archive/phase8_lobby1_only_pruning_sweep/
                                               (23 files, 614 KB — scripts,
                                                raw per-fold and per-seed
                                                results, statistics, logs,
                                                4 figures, README)
FINAL_PRESENTATION/make_phase8_figures.py
FINAL_PRESENTATION/figures/fig_phase8_*.png    (4 figures)
submission_docs/PHASE8_FINDINGS_REPORT.md
```

### Files modified

`FINAL_REPORT/FINAL_PROJECT_REPORT.md` (new Section 21.2, abstract,
conclusion, Section 16.2 cross-reference, future work item 6; subsequent
subsections renumbered 21.3–21.5) and its DOCX/PDF rebuilds;
`FINAL_PRESENTATION/make_presentation.py` (slide 13 text, new slide 14,
conclusion renumbered to 15, future-work bullet) and its PPTX/PDF rebuilds;
`PROJECT_MASTER_STATUS.md`; `PROJECT_CHANGELOG.md`;
`PROJECT_FILE_INVENTORY.md`; `submission_docs/FINAL_PROJECT_AUDIT.md`;
`build_submission.py`.

**No research artifact was modified.** The frozen model, its predictions, its
configuration, the 0.4 classification threshold, the Lobby 2 results and the
historical experiment records are all untouched and hash-verified.

### Remaining work

None for this phase. Open items: a pruning criterion free of Lobby 2 data, and
PR-AUC / ROC-AUC for the sweep (not recorded — the pre-registered selector is
F1).


---

## Phase 9 - Faculty-ready demo and final consistency pass (2026-11-18)

### Inspected

`PROJECT_MASTER_STATUS.md`, `PROJECT_CHANGELOG.md`,
`PROJECT_FILE_INVENTORY.md`, `FINAL_SUBMISSION/FINAL_PROJECT_AUDIT.md`, the
final report, the presentation source, the demo source and README, and the
Phase 8 methodology and findings. Confirmed which small research-record files
are shipped in the submission and therefore safe for the demo to read at
runtime.

### Implemented

The Streamlit application was **restructured, not rewritten**. All working
components - model loading, feature-interface validation, positive-class
resolution from `model.classes_`, scoring, charts and the verification suite -
are unchanged.

| Change | Reason |
|---|---|
| Tabs reordered into Overview -> Dataset -> Features -> Model & Prediction -> Evaluation -> Limitations | The previous order asked a viewer to understand a prediction before seeing the data or features |
| Dataset split out of Overview; Visualizations merged into Evaluation | Removed a duplicated confusion matrix and reunited charts with the numbers they illustrate |
| Landing page rewritten in plain language with a five-step workflow diagram | Purpose graspable in about 30 seconds without an equation |
| Added a "How to demonstrate this project" expander | Tab-by-tab script plus the two most likely questions and their answers |
| Technical depth moved behind "Technical detail" expanders | Nothing removed; the main flow stays readable to a non-specialist |
| New deployment-comparison chart on the Dataset tab | Sessions, tracked people, usable tracks and interaction rate, read from `splits.json`, `retention_report.json` and `majority_baseline_results.csv` |
| Two-threshold explainer on the Model tab | 0.6 pruning vs 0.4 classification, shown side by side |
| Explicit warning that ROC-AUC does not imply a high F1 | The two measure different properties |
| Plain-language metric table and baseline comparison on Evaluation | Majority-class 0.0000, always-positive 0.0923, model 0.3371 |
| Phase 8 summary added to the Limitations tab | The demo previously did not mention Phase 8 at all |

### Files created

```
submission_docs/FINAL_HANDOVER.md
```

### Files modified

```
demo/app.py             restructured into the six-stage journey
demo/config.py          paths to four shipped record files; DISCLAIMER_PHASE8,
                        DISCLAIMER_LOBBY_SHIFT
demo/visualization.py   added lobby_comparison_figure()
demo/README.md          tab table replaced to match the new structure
build_submission.py     ships FINAL_HANDOVER.md
PROJECT_MASTER_STATUS.md, PROJECT_CHANGELOG.md
```

### Tests executed and results

- `test_demo.py` from the development directory - **58/58 passed**.
- `test_demo.py` from the submission directory - **57/57 passed**.
- App launched from the development directory (port 8520) and from the
  submission directory (port 8521); both started with **no exceptions**.
- All six tabs opened and rendered in a browser.
- "Random sample" button clicked: drew a new sample and updated the
  prediction, gauge and verdict.
- Dataset panel verified from the submission layout - the comparison chart
  rendered and no "files not available" fallback appeared.
- All five "matches frozen" badges present in the submission copy.
- Server logs: **0 errors**, only `use_container_width` deprecation notices.
- Frozen artifact SHA-256 (6 files): **all unchanged**.
- Cross-surface consistency scan over title, model identity, feature counts,
  both thresholds, Lobby 2 metrics and Phase 8 findings: consistent, with
  **0 suspicious numeric variants**.

**Not confirmed:** the outcome-type dropdown's option list opens in a portal
the test harness could not click, so filter-by-outcome was not verified by an
automated click. The underlying code path is exercised by `test_demo.py`.

### Issues encountered and fixed

1. **Cross-tab variable leak** - `counts` was defined in the Features tab and
   used in the Model tab. Moved to module level before the tabs are created.
2. **Truncated `demo/README.md`** - a helper script opened the file for writing
   and then failed on a malformed emoji escape (a surrogate pair written as two
   `\u` escapes), leaving it at 0 bytes. Restored byte-for-byte from the
   shipped copy in `FINAL_SUBMISSION/03_Demo_Application/README.md`, then
   re-applied the edit using an atomic temp-file-and-rename write. Verified at
   13,582 bytes / 313 lines.
3. **Negation inside bold markup** - "It is **not** running on a robot" inverts
   if styling is stripped. Rephrased so the negation sits in plain text.

### Remaining work

None. Open research items are unchanged and listed in
`PROJECT_MASTER_STATUS.md` section 6 and `FINAL_SUBMISSION/FINAL_HANDOVER.md`
section 7.


---

## Phase 10 - Demo usability pass and illustrations (2026-11-18)

Interface and usability work only. **No model, feature extraction, prediction
logic, sample data, threshold, metric, frozen artifact or research conclusion
was changed.**

### Implemented

**Four flat-vector SVG illustrations** in `demo/assets/illustrations/`, drawn
in the project's navy / blue / teal palette, each with a subtle looping
animation where motion aids understanding:

| File | Where | What it shows |
|---|---|---|
| `hri_lobby.svg` | Overview | A person crossing a lobby toward the robot, the robot sensing and turning to follow |
| `pipeline.svg` | Overview, Features | Observation -> feature extraction -> XGBoost -> prediction, with the 0.4 cut-off |
| `skeleton_pose.svg` | Dataset | Tracked body joints, joint angles, and why orientations were kept |
| `relative_position.svg` | Dataset | Top-down distance and facing angle, and why absolute position was removed |

They are real asset files but are **inlined** into the page at runtime, so no
static-file route or working-directory assumption can break them. Total weight
is about 15 KB; no network request is made.

**Usability improvements:**

- `glossary.py` - a plain-language, one-sentence definition of every technical
  term used in the application. Surfaced three ways: as `help=` tooltips on
  controls and metrics, as captions beside charts, and as a searchable
  **Plain-language glossary** expander in the sidebar. No terminology was
  removed.
- The **Model & Prediction** tab was reorganised into explicit **Step 1
  (choose outcome type) -> Step 2 (pick an observation) -> Step 3 (the
  result)**, with an instruction banner at the top, a primary-styled
  **Random sample** button that shows how many observations match the filter,
  a slider that reports position ("showing 81 of 300"), the full observation
  identifier in the Step 3 heading, and a **"What do TP, TN, FP and FN mean?"**
  expander containing the two-by-two outcome table.
- Predicted probability, the model's prediction and the actual outcome are
  three separate labelled metrics, each with its own caption and tooltip.
- A **takeaway** callout at the top of the Dataset, Features, Model,
  Evaluation and Limitations tabs states the one point before the evidence.
- The active tab is now visually unmistakable (filled background, heavier
  weight, larger text).
- The sidebar states that the frozen configuration is read-only and that no
  control can change it.
- A negation set in bold ("It is **not** running on a robot") was rephrased so
  the meaning does not invert if styling is stripped.

### Files created

```
demo/glossary.py
demo/illustrations.py
demo/assets/illustrations/hri_lobby.svg
demo/assets/illustrations/pipeline.svg
demo/assets/illustrations/skeleton_pose.svg
demo/assets/illustrations/relative_position.svg
```

### Files modified

```
demo/app.py              illustrations, glossary tooltips, step-by-step
                         prediction panel, takeaway callouts, tab CSS
demo/README.md           folder structure updated
build_submission.py      ships glossary.py, illustrations.py and the SVG
                         assets; submission cleanup now tolerates Windows
                         directory locks
PROJECT_MASTER_STATUS.md, PROJECT_CHANGELOG.md
```

### Tests executed and results

- `test_demo.py` from the development directory - **58/58 passed**.
- `test_demo.py` from the submission directory - **57/57 passed**.
- App launched from the development directory and from the submission
  directory; both started with **no exceptions**.
- All six tabs opened and rendered in a browser.
- **All four outcome displays verified individually** by operating the outcome
  filter: TP (p = 0.676, Interaction / Interaction), TN (p = 0.112, No
  interaction / No interaction), FP (p = 0.544, Interaction / No interaction),
  FN (p = 0.033, No interaction / Interaction, shown as INCORRECT PREDICTION
  with the False Negative explanation). The outcome dropdown, previously
  unverified, is **now confirmed operable**.
- "Random sample" button drew a new observation and updated every field.
- All four illustrations confirmed rendering **from the submission directory**.
- Submission manifest: 162 files, 0 mismatches.
- Frozen artifact SHA-256 (6 files): all unchanged.

### Issues encountered and fixed

1. **Illustrations rendered as raw source text.** Streamlit renders markdown
   around raw HTML, and markdown treats a line indented by four or more spaces
   as a code block - so the nested, indented elements of a pretty-printed SVG
   appeared as visible source. `illustrations.load_svg()` now strips XML
   comments and collapses the markup to a single line before inlining. The
   files on disk stay readable and diffable.
2. **Caption overflowed its box** in `relative_position.svg`. Split across two
   lines and the box made taller.
3. **Missing modules in the submission build.** `glossary.py`,
   `illustrations.py` and the SVG assets were not in the explicit copy list,
   so the shipped demo would have failed to import. Added, and verified by
   running the suite and the app from the submission folder.
4. **Submission rebuild failed on a Windows directory lock.** A just-emptied
   folder refused `rmdir` while OneDrive still held it, leaving the submission
   half-deleted. The cleanup now retries and then degrades to emptying the
   tree, which is safe because the manifest lists files rather than folders.

### Remaining work

None.


---

## Phase 11 - Global semantic colour system (2026-11-18)

Presentation only. **No model, prediction logic, sample data, threshold,
metric, frozen artifact, report or presentation was changed.**

### The palette

| Colour | Hex | Meaning |
|---|---|---|
| Dark navy | `#2B4A6F` | Headings and primary text |
| Blue | `#4C78A8` | Informational content, methodology, workflow, the 0.4 decision threshold |
| Teal | `#2A9D8F` | Correct predictions (TP/TN), passed checks, positive results |
| Amber | `#E4A33A` | Incorrect predictions (FP/FN), limitations, caveats, cautions |
| Grey | `#8A94A6` | Supporting and secondary detail |
| Red | `#C44E52` | **Genuine technical failures only** |

### What changed

- **Confusion matrix rebuilt.** Previously a single-hue blue heatmap; now each
  cell is drawn as its own shape, teal for the correct cells (TN, TP) and
  amber for the mistakes (FP, FN), with opacity encoding the row-normalised
  rate. Teal and amber differ in hue *and* lightness, and every cell still
  prints its label, count and row percentage, so nothing depends on colour
  alone.
- **Threshold lines are blue dashed** in both the individual-prediction gauge
  and the probability distribution; they were red.
- **The prediction gauge bar now follows correctness** - teal when the model
  got that observation right, amber when it did not.
- **Class series fixed project-wide**: the negative class is blue and the
  positive class is teal, in the probability distribution, the class
  distribution and the deployment comparison.
- **ROC curve recoloured** from amber to blue, matching the PR curve; both
  keep grey reference lines.
- **Per-sample mean / std / delta** recoloured to blue / grey / teal.
- **Badges split by meaning**: `pill-ok` teal (passed), `pill-bad` amber (an
  incorrect prediction), `pill-err` red (a failed integrity check or a metric
  that no longer matches the frozen record - genuine technical failures).
- **Two red alert boxes became amber warnings**: the class-imbalance caution
  and the orientation-pruning disclosure. These are research caveats, not
  application errors. The two `st.error` calls that remain are for a missing
  artifact and a failed model validation.
- **Takeaway callouts** are blue by default with an amber `caution` variant,
  used on the Limitations tab.
- **Workflow step numbers** recoloured amber to blue; the "Test once" step and
  the integrity badges moved from green to teal.
- **Illustrations updated**: the 0.4 cut-off in `pipeline.svg` is now blue,
  and the "Removed" caveat box in `relative_position.svg` is amber.
- Captions that described a "dashed red line" now say "dashed blue line", and
  the demonstration guide refers to the teal rather than green badges.

### Tests executed and results

- `test_demo.py` from the development directory - **58/58 passed**.
- App launched; server log shows **0 exceptions**.
- **All six tabs** re-inspected in a browser after the recolour.
- **All four prediction outcomes** re-checked: the gauge is teal for TP/TN and
  amber for FP/FN, with the blue dashed threshold in every case.
- Confusion matrix verified: TN teal 95.9 %, FP amber 4.1 %, FN amber 63.6 %,
  TP teal 36.4 %.
- Source scan: the only remaining red is the `pill-err` rule.
- Submission rebuilt - 162 files, 0 mismatches; frozen artifacts unchanged.

### Issues encountered and fixed

1. **Unreadable text in the FN cell.** The first version used white text
   whenever a cell's rate exceeded 0.55, which put white on mid-amber. White
   is now used only on the deep teal fills; amber cells always take dark navy
   text.
2. **Streamlit did not reload the edited chart module**, so a first
   verification pass showed stale colours. Confirmed by restarting the server
   rather than trusting the hot reload.

### Remaining work

None.


---

## Phase 12 - IEEE conference paper (2026-12-06)

New deliverable. No model, prediction logic, data, threshold, metric, frozen
artifact, report or presentation was changed.

### Implemented

A conference-format paper condensed from the 35-page project report, in
`FINAL_PAPER/`. Ten sections, seven tables, ten references, no figures;
roughly 3,900 words of body prose.

The text lives in `paper_content.py` as structured data, and `build_paper.py`
renders it into both the IEEEtran LaTeX source and a two-column Word
document. Generating both from one source means the two formats cannot drift
apart.

Section VII is given over to the selection-bias audit: the feature-pruning
cut-off was originally chosen with the test deployment visible, and the
section reports the leakage-controlled re-run along with what it does not
repair.

### Files created

```
FINAL_PAPER/paper_content.py     the paper text (edit here)
FINAL_PAPER/build_paper.py       renders .tex and .docx
FINAL_PAPER/ieee_paper.tex       IEEEtran source
FINAL_PAPER/ieee_paper.docx      two-column Word version, 10 pages
FINAL_PAPER/ieee_paper.pdf       PDF of the Word version
FINAL_PAPER/README.md            how to compile and what to cut for length
```

### Files modified

`build_submission.py` (ships the paper under
`01_Final_Report/IEEE_Paper/`), `PROJECT_MASTER_STATUS.md`,
`PROJECT_CHANGELOG.md`.

### Tests executed and results

- **Numerical audit: 24/24 headline figures** in the paper matched against
  `final_frozen_config.json`, `full45_pivot_table.csv`,
  `temporal_ablation_3way.csv`, `retention_report.json`,
  `inference_latency_results.json` and the Phase 8 per-fold table.
- **LaTeX structural validation**: environments balanced, braces balanced,
  all seven tables column-consistent, required IEEEtran pieces present,
  10 sections and 10 bibitems.
- **Unicode audit**: thin space (21 occurrences) and minus sign (11) are not
  defined by `inputenc` and would have failed to compile. Both, plus en/em
  dashes, curly quotes and angle brackets, are now mapped to LaTeX commands.
  Only two non-ASCII characters remain, the accented surnames in references
  4 and 1, which `utf8` with T1 handles.
- Word export: 10 pages, 4,639 words.
- Submission rebuilt: 168 files, 0 mismatches.

### Not tested

**The LaTeX has not been compiled.** There is no LaTeX toolchain on this
machine, so the `.tex` has been checked structurally but never run through
pdflatex. Status is therefore COMPLETED BUT NOT FULLY TESTED until it is
compiled on Overleaf or locally.

### Remaining work

Compile the `.tex` and fix anything the first real compile surfaces. If a
strict 6-page limit applies, cut Table II and tighten Section VIII.


---

## Phase 13 - Paper restyled to a reference template; deck de-densified (2026-12-07)

Presentation and formatting only. No model, prediction logic, data,
threshold, metric or frozen artifact was changed; all six frozen SHA-256
digests are unchanged.

### Paper restructured onto a supplied reference layout

The user supplied a conference paper (cross-site solar forecasting, Amrita
Bengaluru) as a formatting model. Its structure was extracted and matched:

| Reference convention | Applied here |
|---|---|
| Nine sections | Same nine, same order |
| Literature Survey with thematic subsections closing on a Research Gap | Four themes plus Research Gap |
| A comparison table of related studies | Table I, Study / Subject / Cross-site |
| Datasets and Preprocessing as separate top-level sections | Preprocessing split out, six subsections |
| A pipeline figure opening the Method | Fig. 1, with the matching caption convention |
| Discussion and Limitations combined | Merged into Section VIII |
| Roughly 3,700 words | 3,343 words of body prose |

Earlier the paper ran ten sections with preprocessing folded into the method
and no related-work table.

### Author block

Rewritten to the reference's layout: one column per author carrying name,
department, school, university, city and contact address. The faculty
supervisor from the reference paper was added as third author at the user's
instruction. Student addresses follow the pattern visible in the reference
(`bl.en.u4rae<roll>@bl.students.amrita.edu`) and **should be confirmed before
submission**, as should the supervisor's department, which the reference
lists as Mechanical Engineering while the students sit in Robotics and
Artificial Intelligence.

### Stranded conclusion heading

In the Word build the Conclusion heading sat at the foot of the left column
with its text starting in the right one. Section and subsection headings now
carry keep-with-next, so a heading moves to the next column with its first
paragraph. Verified by querying every heading's page and horizontal position
through Word: nine section headings checked, none stranded.

### Figures added

Three figures sized for the IEEEtran page rather than reused from the slides,
since a figure drawn at slide scale becomes illegible at a 3.5 in column.
Written as PDF for LaTeX and 400 dpi PNG for Word.

| File | Placement | Content |
|---|---|---|
| `fig_pipeline` | Method, single column | Source and target branches meeting at the freeze point |
| `fig_curves` | Results, both columns | Precision-recall and ROC on the held-out deployment |
| `fig_audit` | Discussion, single column | Paired differences from the frozen cut-off with 95 % intervals |

### Citation order

IEEE numbers references by first appearance. Ours ran 1-7, 9, 10, 8 because
scikit-learn was cited after the two precision-recall references. The list
was reordered and the in-text citations renumbered; first-use order is now
sequential 1-10.

### Deck slides de-densified

Five slides carried too much text to project. Detail moved into the speaker
notes rather than being deleted.

| Slide | Before | After |
|---|---:|---:|
| 13 Discussion and limitations | 250 | 134 |
| 14 Selection-bias investigation | 196 | 155 |
| 15 Conclusion | 173 | 129 |
| 2 Problem statement | 182 | 150 |
| 3 Objectives and contribution | 154 | 117 |

### Tests executed and results

- All nine section headings checked for stranding through Word: none.
- Author block verified as a three-column borderless table with the correct
  six lines per author.
- Table captions I-VII and figure captions 1-3 verified in sequence, and the
  in-text references to them checked against the actual numbering.
- Section cross-references re-resolved after the renumbering: "Section III"
  points at Dataset, "Section VIII" at Discussion and Limitations.
- LaTeX structural validation: environments and braces balanced.
- All 15 slides re-rendered and inspected.
- Submission rebuilt: 175 files, 0 mismatches, 22.5 MB.

### Issues encountered and fixed

1. **Reference PDF could not be rendered** for reading; `pypdf` was added to
   the documentation environment and the text extracted instead.
2. **Patch scripts repeatedly failed** on escape handling, because the deck
   source mixes literal characters with textual escape sequences. Resolved by
   switching to line-indexed edits for those blocks.
3. **An orphan bullet** was introduced on slide 3 when a long bullet was split
   across two list entries. Caught in the render and merged back.
4. **A user-created `.venv-demo`** inside the submission folder was being
   deleted and hashed into the manifest, inflating it to 276 files and 304 MB.
   The builder now leaves virtual environments alone and excludes them from
   the manifest.

### Still not done

The LaTeX has not been compiled; there is no LaTeX toolchain on this machine.
It passes structural validation only. The Word build is 10 pages, which a
real IEEEtran compile should reduce to roughly six or seven.
