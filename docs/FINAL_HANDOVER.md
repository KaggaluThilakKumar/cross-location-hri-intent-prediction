# FINAL HANDOVER

**Project:** Cross-Location Generalization of Human-Robot Interaction Intent Prediction
**Date:** 2026-11-18
**State:** Complete and submission-ready.

---

## 1. What changed in the demo

The application was **restructured, not rewritten**. Every working component —
model loading, feature-interface validation, positive-class resolution,
scoring, the charts, the 58-check verification suite — is unchanged. What
changed is the order information is presented in and how much of it is visible
at once.

| Change | Why |
|---|---|
| Four flat-vector **SVG illustrations** (lobby scene, pipeline, skeleton pose, relative position) in navy/blue/teal, inlined at runtime | A faculty member sees what the robot observes before reading about it |
| **Plain-language glossary** (`glossary.py`) surfaced as tooltips, captions and a sidebar expander | Every technical term explained in one sentence, without removing the terminology |
| Model & Prediction reorganised into **Step 1 / Step 2 / Step 3** with an instruction banner | Makes the main interactive demonstration obvious and operable without help |
| **Takeaway callout** at the top of each tab | States the point before the evidence |
| Active tab given a filled background and heavier weight | You can always tell where you are |
| Six tabs reordered into a single narrative: **Overview → Dataset → Features → Model & Prediction → Evaluation → Limitations** | The old order (Overview, Sample prediction, Prediction explanation, Aggregate evaluation, Visualizations, Limitations) asked a viewer to understand a prediction before seeing the data or the features |
| **Dataset** split out of Overview into its own tab | Dataset description was previously buried under the objective |
| **Visualizations** merged into **Evaluation** | The two tabs duplicated the confusion matrix and separated charts from the numbers they illustrate |
| Landing page rewritten in plain language, with a five-step workflow diagram | A faculty member should grasp the purpose in about 30 seconds without meeting an equation |
| Added **"How to demonstrate this project"** expander on the Overview tab | A tab-by-tab script, plus the two questions most likely to be asked and their answers |
| Technical depth moved behind expanders labelled **Technical detail** | The 1,053-value feature inspector, the exact input layout, metric definitions and the feature-importance table are all still there, just not in the main flow |
| New deployment-comparison chart on the Dataset tab | Sessions, tracked people, usable tracks and interaction rate for Lobby 1 vs Lobby 2, read from the project's own record files |
| Two-threshold explainer on the Model tab | **0.6 = feature pruning**, **0.4 = classification probability**. Shown side by side so they cannot be confused |
| Explicit warning that ROC-AUC does not imply high F1 | The two measure different properties; the Evaluation tab now says so directly |
| Plain-language "what each metric means" table | Precision, recall, F1, PR-AUC and ROC-AUC explained in one line each |
| Baseline comparison promoted onto the Evaluation tab | Majority-class 0.0000, always-positive 0.0923, model 0.3371 (3.65x the floor) |
| **Phase 8 added to the Limitations tab** | Previously the demo did not mention it at all while the report and deck did |
| Sample-prediction panel states that every sample is a real recorded observation | Removes any implication that inputs are synthetic or hand-entered |

**Nothing frozen was touched.** No model was trained, no experiment re-run, no
Lobby 2 evaluation performed, no candidate created, no threshold changed, no
frozen prediction or historical output modified.

### Files modified

```
demo/app.py              restructured into the six-stage journey
demo/config.py           added paths to four small research-record files;
                         added DISCLAIMER_PHASE8 and DISCLAIMER_LOBBY_SHIFT
demo/visualization.py    added lobby_comparison_figure()
demo/README.md           tab table replaced to match the new structure
```

---

## 2. How the demo is structured

| # | Tab | Answers |
|---|---|---|
| 1 | **Overview** | What problem is this, and why does it matter? |
| 2 | **Dataset** | What data is this built on, and what is the target label? |
| 3 | **Features** | What does the model actually observe? |
| 4 | **Model & Prediction** | What is the model, and what does one prediction look like? |
| 5 | **Evaluation** | How well does it do, and against what baseline? |
| 6 | **Limitations** | What does this not show? |

The sidebar always displays the frozen configuration and live integrity
checks, so the configuration under discussion is visible from any tab.

---

## 3. Recommended faculty demonstration sequence

Roughly five minutes, left to right. The same script is inside the app under
**Overview → "How to demonstrate this project"**.

1. **Overview** — "A robot should know who is about to approach it, and keep
   knowing it after being moved to another building." Point at the five-step
   diagram, ending on *Freeze* and *Test once*.
2. **Dataset** — "Two lobby deployments of the same robot. We train on one and
   hold the other out entirely." Point at the comparison chart and the
   class-imbalance warning.
3. **Features** — "Half a second of skeleton and robot-relative geometry,
   summarised three ways: 351 x 3 = 1,053 numbers." Mention that absolute
   position was removed because it fingerprints the room.
4. **Model & Prediction** — "This is the frozen model." Then pick
   **FP — false alarm** and **FN — missed interaction** from the outcome
   filter. Those are the honest cases and they demonstrate confidence.
5. **Evaluation** — "Every number here is recomputed live from the stored
   predictions and checked against the frozen record." Point at the five green
   *matches frozen* badges, then the confusion matrix, then the baselines.
6. **Limitations** — "Here is what this does not show, including a
   methodological mistake we found and disclosed." Cover the pruning-threshold
   disclosure and Phase 8.

**Two likely questions, with answers:**

- *"F1 of 0.34 is low, isn't it?"* — Against the right baseline it is not. The
  always-positive predictor scores 0.0923 and the majority-class predictor
  scores 0.0000 while being 95.16 % "accurate". The model is 3.65x the
  meaningful floor. More importantly ROC-AUC 0.8801 shows the *ranking* is
  strong; it is the fixed threshold that does not transfer.
- *"Did you tune on the test set?"* — Partly, and we say so. The feature-pruning
  threshold was originally chosen while Lobby 2 was visible. Phase 8 re-ran
  that one decision on Lobby 1 alone and found 0.6 competitive, but it does
  not erase the original bias.

---

## 4 & 5. How to launch, with exact commands

### From the final submission directory

First time only — create the environment:

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML\FINAL_SUBMISSION\03_Demo_Application"; py -3.13 -m venv .venv-demo
```

```powershell
.\.venv-demo\Scripts\python.exe -m pip install -r requirements.txt
```

Run the demo:

```powershell
.\.venv-demo\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints a local URL (default <http://localhost:8501>) and opens it.
Stop with `Ctrl+C`.

### From the development directory (environment already built)

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML\demo"; .\.venv-demo\Scripts\python.exe -m streamlit run app.py
```

### Verification suite

```powershell
.\.venv-demo\Scripts\python.exe test_demo.py
```

Expect **58/58** from the development directory and **57/57** from the
submission directory. The one extra check is a SHA-256 integrity test on the
315 MB cached parquet, which is not shipped.

**Dependencies** are pinned in `requirements.txt`: Streamlit 1.67.0,
pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, xgboost 3.4.1, joblib 1.6.0,
pyarrow 26.0.1, plotly 7.1.0, scipy 1.18.1, on CPython 3.13.

---

## 6. Test results — what was actually executed

| Test | Executed | Result |
|---|---|---|
| `test_demo.py`, development directory | yes | **58/58 passed** |
| `test_demo.py`, submission directory | yes | **57/57 passed** |
| App launched, development directory (port 8520) | yes | started, no exceptions |
| App launched, submission directory (port 8521) | yes | started, no exceptions |
| All six tabs opened in a browser | yes | all rendered |
| "Random sample" button | yes | drew a new sample; prediction, gauge and verdict all updated |
| Outcome-type dropdown, all four settings | yes | **TP** p=0.676 (Interaction / Interaction), **TN** p=0.112 (No interaction / No interaction), **FP** p=0.544 (Interaction / No interaction), **FN** p=0.033 (No interaction / Interaction, flagged INCORRECT with the False Negative explanation) |
| Four SVG illustrations render from the submission folder | yes | all four present and drawn |
| Dataset panel from the submission layout | yes | comparison chart rendered; no "files not available" fallback |
| Five "matches frozen" badges, submission copy | yes | all five present |
| Server logs checked for exceptions | yes | **0 errors**; only `use_container_width` deprecation notices (server-side only, valid in the pinned Streamlit 1.67.0) |
| Browser console errors | yes | none in the retained buffer |
| Frozen artifact SHA-256 (6 files) | yes | all unchanged |
| Submission manifest | yes | 155 files, 0 mismatches |

Nothing above is claimed that was not run.

---

## 6b. The IEEE paper

A conference-format paper sits alongside the project report, condensed from
it and laid out on a supplied reference template: nine sections, a
literature-survey table, a separate preprocessing section, three figures,
seven tables and ten references.

Three things to know before submitting it:

- **The LaTeX has not been compiled.** No LaTeX toolchain exists on this
  machine, so `ieee_paper.tex` passes structural validation only. Upload it
  to Overleaf together with the `figures` folder, set the compiler to
  pdfLaTeX, and expect to fix something small on the first run.
- **Length.** The Word build is 10 pages; a real IEEEtran compile should give
  roughly six or seven. For a hard six-page limit, cut Table III and tighten
  the back half of Section VIII.
- **Author details need confirming.** Student email addresses were inferred
  from the pattern visible in the reference paper, and the supervisor is
  listed under Mechanical Engineering because that is the department the
  reference shows. Check both before submission.

Edit the text in `paper_content.py` and re-run `build_paper.py`; it
regenerates the LaTeX and the Word version together, so the two cannot drift
apart.


## 7. Remaining genuine limitations

**In the research** (unchanged, and disclosed in the demo, report, deck and
audit):

1. Two lobby deployments only; a third site is unavailable.
2. One robot platform, so robot identity and location are confounded.
3. Not subject-disjoint — PAR-D has no persistent person identifier.
4. `future_interaction` is a proxy label, not psychological intent.
5. The historical pruning-threshold selection bias **remains**. Phase 8
   corroborates that 0.6 is competitive; it does not eliminate the bias.
6. `lobby_shift` is a Lobby-1-vs-Lobby-2 statistic, so the pruning *criterion*
   is not independent of Lobby 2. Only the threshold *value* was
   leakage-controlled.
7. PR-AUC and ROC-AUC were not collected for the Phase 8 sweep.
8. The frozen evaluation reproduces from cached features, agreeing to about
   2.976e-08 — floating-point level, not bit-for-bit identical.

**In the demo:**

9. `use_container_width` is deprecated in newer Streamlit. It works in the
    pinned 1.67.0; a future unpinned upgrade would need `width=` instead.
10. The bundled 1,200-sample set is stratified across confusion cells and is
    therefore deliberately unrepresentative of the true class balance. It is
    used only for inspection; every aggregate number comes from the full
    55,042-row record. The app states this on both relevant tabs.

---

## 8. Report and presentation consistency — verified

Checked across the demo, report, presentation source, final README, master
status and audit:

| Item | Status |
|---|---|
| Project title | consistent |
| Model identity (`fused_refined_0.5s_XGBoost`, Candidate B) | consistent |
| 351 base features / 1,053 inputs | consistent on all 8 surfaces |
| Classification threshold 0.4 | consistent |
| Pruning threshold 0.6, kept distinct from 0.4 | consistent |
| Lobby 2 metrics and confusion matrix | consistent, and matching `final_frozen_config.json` |
| Phase 8 findings | consistent |
| Limitations wording | consistent |
| Report length (35 pages, 10,172 words) | accurate where stated |
| Deck length (15 slides) | accurate where stated |
| Wrong-variant scan | 0 suspicious numbers |

The presentation PPTX and PDF were **not** regenerated in this pass — their
source did not change.

---

## 9. Submission manifest

**Valid.** 155 files, 21.2 MB, 0 hash mismatches, verified read-only after the
final build.

---

## 10. Exact paths

| Deliverable | Path |
|---|---|
| **Demo (submission)** | `FINAL_SUBMISSION\03_Demo_Application\app.py` |
| Demo (development) | `demo\app.py` |
| **Report** | `FINAL_SUBMISSION\01_Final_Report\FINAL_PROJECT_REPORT.pdf` (+ `.docx`, `.md`) |
| **IEEE paper** | `FINAL_SUBMISSION\01_Final_Report\IEEE_Paper\ieee_paper.pdf` (+ `.tex`, `.docx`, `figures\`) |
| **Presentation** | `FINAL_SUBMISSION\02_Final_Presentation\FINAL_REVIEW_PRESENTATION.pptx` (+ `.pdf`) |
| **Submission folder** | `C:\Users\kagga\OneDrive\Documents\Desktop\ML\FINAL_SUBMISSION` |
| Submission front page | `FINAL_SUBMISSION\FINAL_README.md` |
| Audit | `FINAL_SUBMISSION\FINAL_PROJECT_AUDIT.md` |
| Phase 8 archive | `historical_experiment_archive\phase8_lobby1_only_pruning_sweep\` |
| Frozen model | `outputs\models_full45\fused_refined_0.5s_XGBoost.joblib` |
| Project root | `C:\Users\kagga\OneDrive\Documents\Desktop\ML` |

Large files excluded from the submission for size (the 315 MB and 296 MB
cached parquets, `cleaned_data.parquet`, `ML_COMPRESSED.zip`) remain in the
project root and are documented in `FINAL_README.md` section 6.
