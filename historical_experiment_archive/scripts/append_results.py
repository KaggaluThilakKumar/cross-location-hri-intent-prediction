import os
ML_DIR = os.path.expanduser("~/mnt/ML")
path = f"{ML_DIR}/outputs/RESULTS.md"

addition = r"""

## 14. Classification probability threshold — properly selected (Lobby 1 only)

Every result above this point (sections 1-13) used the **default classification threshold of 0.5** without ever actually testing whether 0.5 was the right choice. This is a different parameter from the orientation-feature-drop threshold (0.6, sections 2-3/13) — that one decides which *columns* to keep; this one decides, given a trained model's output probability, where the cutoff for "predict interaction" sits.

Swept thresholds 0.1-0.9 at the frozen config (`fused_refined`, 0.5s, XGBoost) using the same 5-fold session-level CV **inside Lobby 1 only** (`outputs/threshold_sweep_summary.csv`):

| Threshold | Mean CV F1 | Std | Mean Precision | Mean Recall |
|---|---|---|---|---|
| 0.1 | 0.3376 | 0.087 | 0.2337 | 0.6825 |
| 0.2 | 0.3749 | 0.093 | 0.2845 | 0.6151 |
| 0.3 | 0.3893 | 0.098 | 0.3177 | 0.5583 |
| **0.4** | **0.3971** | 0.106 | 0.3507 | 0.5082 |
| 0.5 (old default) | 0.3915 | 0.105 | 0.3790 | 0.4487 |
| 0.6 | 0.3805 | 0.110 | 0.4101 | 0.3906 |
| 0.7 | 0.3606 | 0.107 | 0.4550 | 0.3283 |
| 0.8 | 0.3325 | 0.100 | 0.5339 | 0.2675 |
| 0.9 | 0.2384 | 0.082 | 0.6376 | 0.1641 |

**Selected threshold: 0.4** (highest mean CV F1, selected on Lobby 1 only, never on Lobby 2). This is close to 0.5, not a dramatic change — but it is the first time the threshold was actually chosen rather than assumed. The dataset's positive class is rare (~4.8%), so there was no reason to expect 0.5 to be optimal; 0.4 trades some precision for materially higher recall (0.51 vs 0.45 at CV level).

Threshold is now **frozen at 0.4** for all further steps.

## 15. Majority-class baseline

Distinct from the existing "always-predict-positive" trivial baseline (F1 = 0.0923, section on Step-0 sanity check). The **majority-class baseline** predicts "no interaction" (the actual majority class, ~95% of rows) for every window — the more standard baseline.

| Split | n | Positive | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Within-location val (L1) | 13,145 | 375 | 97.15% | 0.0 | 0.0 | **0.0** |
| Cross-location test (L2) | 55,042 | 2,664 | 95.16% | 0.0 | 0.0 | **0.0** |

As expected, positive-class F1 = 0 by construction (the classifier never predicts the positive class). High accuracy here (95-97%) is a textbook illustration of why accuracy is the wrong metric for this task — it's exactly the trap positive-class F1 was chosen to avoid. Both baselines are kept: always-positive (F1=0.0923) is the floor for "what if you just guessed the rare class," majority-class (F1=0.0) is the floor for "what if you ignored the rare class entirely." The frozen model (F1=0.3371, see section 18) clears both by a wide margin.

## 16. Temporal representation ablation: mean vs. mean+std vs. mean+std+delta

The existing fig4 compared only two points (mean-only vs. mean+std+delta) and, on inspection, the "mean-only" side used the *unrefined* 384-column `fused` set rather than the final 351-column `fused_refined` set — an apples-to-oranges comparison left over from before the feature review. Redone here with the **same** feature set (`fused_refined`, 351 base columns), same window (0.5s), same classifier (XGBoost), same splits, same threshold (0.5, to stay comparable with all other same-feature-set numbers) — only the temporal representation changes:

| Temporal representation | Features | Within-F1 | Within-Prec | Within-Rec | Cross-F1 | Cross-Prec | Cross-Rec | Cross-PR-AUC |
|---|---|---|---|---|---|---|---|---|
| Mean only | 351 | 0.3459 | 0.3802 | 0.3173 | 0.2878 | 0.2783 | 0.2980 | 0.2315 |
| Mean + Std | 702 | 0.3427 | 0.4120 | 0.2933 | 0.2922 | 0.3274 | 0.2639 | 0.2603 |
| **Mean + Std + Delta (frozen)** | 1053 | 0.3836 | 0.4674 | 0.3253 | **0.3275** | 0.3421 | 0.3142 | 0.2890 |

Reading this honestly: adding **Std alone** over mean-only gives a small cross-location gain (+0.0044 F1). Adding **Delta** on top is what delivers the large jump (+0.0353 F1, more than 7x the Std-alone contribution). This answers the document's question directly: **Delta (directional change across the window) is the dominant contributor**, not Std. Std still helps a little and is kept because it's cheap and doesn't hurt — not because it drives the result. This is descriptive, not causal — XGBoost feature importance (section 4 / fig 6) separately shows a `cart_to_spine_chest_cos__delta` feature ranked 3rd overall, consistent with this ablation but not proof of mechanism.

## 17. 5-seed robustness check (Lobby 1 only)

The frozen config was re-run through the same 5-fold session-level Lobby-1-only CV procedure under 5 different fixed seeds (`42, 123, 2024, 3407, 9999` — chosen arbitrarily, used identically everywhere the seed list appears), each seed producing its own 5-fold CV mean F1 (`outputs_seed_robustness` / `scratch_ml/seed_robustness_results.csv`):

| Seed | CV mean F1 | CV std F1 (within-seed, across folds) |
|---|---|---|
| 42 (original) | 0.3915 | 0.094 |
| 123 | 0.4026 | 0.068 |
| 2024 | 0.4150 | 0.095 |
| 3407 | 0.3712 | 0.033 |
| 9999 | 0.3871 | 0.076 |

**Across the 5 seeds: mean = 0.3935, std = 0.0147.** The spread across seeds (std 0.015) is an order of magnitude smaller than the spread across folds within any single seed (std 0.03-0.10) — the configuration's performance is stable with respect to which random split is used, not a seed=42 fluke. Lobby 2 was **not** touched for this check — it is a Lobby-1-only robustness statement about model/configuration selection, exactly as instructed. The single final frozen model (section 18) is still trained with seed=42, consistent with every previously reported number.

## 18. FINAL frozen configuration and corrected Lobby-2 result

All decisions are now frozen (full record in `outputs/final_frozen_config.json`): feature group `fused_refined` (351 base cols), 0.5s window, mean+std+delta temporal representation, XGBoost (seed=42), orientation-drop threshold 0.6, **classification threshold 0.4** (section 14).

Applying the frozen threshold to the **same already-trained frozen model's** probabilities on Lobby 2 (no retraining — the model itself doesn't change with threshold, only which probabilities count as positive) gives the corrected final result. Lobby 2 was touched exactly once for this — the same single forward pass whose probabilities are reused below and in section 19, never re-queried to pick anything.

| Version | Threshold | F1 | Precision | Recall | PR-AUC | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| OLD (previously reported, never properly selected) | 0.5 | 0.3275 | 0.3421 | 0.3142 | 0.2890 | 0.8801 | 50,768 | 1,610 | 1,827 | 837 |
| **NEW — FINAL (threshold properly selected on Lobby 1 only)** | **0.4** | **0.3371** | 0.3135 | 0.3645 | 0.2890 | 0.8801 | 50,252 | 2,126 | 1,693 | 971 |

PR-AUC and ROC-AUC are threshold-independent (computed from the full probability ranking), so they are unchanged — only the operating point moved. **The corrected final result is F1 = 0.3371** (up from 0.3275), trading some precision for more recall (134 more true positives caught, at the cost of 516 more false positives, out of 55,042 windows). This is the number that should be reported going forward; 0.3275 is kept in the record above as the superseded, improperly-thresholded figure, not deleted.

## 19. Failure-case analysis (real Lobby-2 predictions, frozen model + threshold)

Confusion breakdown at the frozen threshold (0.4): TN=50,252, FP=2,126, FN=1,693, TP=971 (`outputs/lobby2_test_predictions.csv` has every row's probability; `outputs/failure_case_examples.csv` has the selected examples below). All rows are real dataset entries, not constructed.

| Case | Actual | Predicted | Probability | Possible behavioral explanation (cautious, not causal) |
|---|---|---|---|---|
| FP | 0 | 1 | 0.400 | Person 2.8m from robot, no slow-walking signal — probability sits right at the cutoff; a genuinely ambiguous window, not a confident wrong call. |
| FP | 0 | 1 | 0.400 | Person 3.9m away, no slow-walking signal — possibly a pass-by or pause-nearby pattern that briefly resembles an approach. |
| FP | 0 | 1 | 0.400 | Person 3.3m away, same ambiguous profile as the other two borderline FPs. |
| FN | 1 | 0 | 0.400 | Person already close (1.65m) with a mild slow-walking signal (0.33) but just under the cutoff — the signal was present but weak. |
| FN | 1 | 0 | 0.399 | Person close (1.68m), no slow-walking signal despite eventually interacting — the 0.5s window may not yet contain distinctive approach motion. |
| FN | 1 | 0 | 0.0004 | Person at moderate distance (2.53m), no slow-walking signal, yet this track goes on to interact — almost no early signal in this window; the approach behavior likely emerges only after the observed window. |
| TP | 1 | 1 | 0.993 | Very close (0.39m) with a clear slow-walking signal (0.67) — proximity + slow approach is exactly the pattern the model was trained to catch. |
| TP | 1 | 1 | 0.991 | Close (1.08m) with the same slow-walking signal (0.67) — another clean, confident catch. |

Pattern that emerges (descriptive, not a proven mechanism): confident correct catches (TP) combine **short distance** with a **non-zero slow-walking signal**; most false positives examined sit **right at the threshold** rather than being confidently wrong, meaning they are largely a byproduct of the threshold choice at a hard boundary, not of the model confusing clearly different behaviors. Most false negatives examined are also near-threshold, with one genuine "blind" miss (p=0.0004) where the observed 0.5s window simply didn't contain the behavior that later led to interaction — consistent with the known limitation that very short windows can retain more tracks but capture less distinctive motion (section 8/earliness analysis trade-off).

## 20. Inference latency

Measured on the user's own machine (13th Gen Intel Core i5-13450HX, Linux 6.8, Python 3.10.12, XGBoost 3.2.0, scikit-learn 1.7.2), using the already-trained frozen model and one real 3-row (0.5s) Lobby-2 window, 500 repetitions after a 20-iteration warm-up:

| Stage | Mean | Std | Min | Max |
|---|---|---|---|---|
| Feature prep (mean+std+delta over the 3-row window) | 0.052 ms | 0.019 ms | 0.039 ms | 0.234 ms |
| XGBoost `predict_proba` | 0.220 ms | 0.086 ms | 0.145 ms | 0.824 ms |
| **Total inference** | **0.272 ms** | 0.098 ms | 0.185 ms | 0.970 ms |

The data is sampled at 5 Hz (one frame every 200 ms). Measured total inference time (~0.27 ms mean, under 1 ms worst case observed) is roughly 700x smaller than that 200 ms interval. **This only says the trained model's own compute is cheap relative to the sampling interval** — it does not measure sensor acquisition, skeleton tracking, networking, or any other part of a real robot's perception stack, and it does not claim the complete system is real-time. Wording used here follows the document's own suggested phrasing: the measured model inference time is sufficiently small relative to the experimental prediction interval.

## 21. Robot decision policy (simulated application layer, not a physical deployment)

This section describes a **simulated** decision layer that could sit after the frozen model — nothing here was run on physical hardware.

Pipeline: person approaches -> observe 0.5s window -> extract `fused_refined` features (mean+std+delta) -> frozen XGBoost model -> interaction probability -> compare to the frozen threshold (0.4) -> decision.

| Probability vs. threshold | Decision |
|---|---|
| p >= 0.4 | Robot would prepare/initiate a greeting |
| p < 0.4 | Robot continues normal operation / waits |

Error consequences, stated plainly without invented costs:

- **False positive** (model says "will interact," person doesn't): robot would greet or orient toward someone who wasn't approaching to interact — an unnecessary interruption. At the frozen operating point this happens for 2,126 of 55,042 test windows (3.9%).
- **False negative** (model says "no interaction," person does interact): robot would fail to anticipate and might respond only once interaction has already started, losing the "anticipatory" benefit this project is studying. This happens for 1,693 of 55,042 test windows (3.1%).

Both error types matter in HRI for different reasons — false positives risk the robot feeling intrusive or erratic, false negatives risk the robot seeming unresponsive — and this project does not attempt to weigh one against the other numerically (no monetary or safety cost values are assumed). Given precision=0.31 and recall=0.36 at this operating point, the honest statement is: **this probability estimate could be one input to a robot decision policy, but on its own, held-out performance is not sufficient for autonomous action** — consistent with the cautious framing requested for the final report.

## 22. Updated leakage audit (final methodology)

The 5-item checklist from section 10 is extended with the item that section 13 actually resolved, so the checklist reflects the *final* methodology rather than an earlier snapshot:

| # | Check | Result |
|---|---|---|
| 1 | No raw absolute robot/cart coordinates in any feature group | PASS |
| 2 | No cos/sin-encoded absolute robot/cart pose (location fingerprints) | PASS |
| 3 | No target-derived features (`future_interaction`/`currently_interacting` as inputs) | PASS |
| 4 | No future information in window features (each window's mean/std/delta uses only frames `[i, i+w_rows-1]`, label read from that same last frame) | PASS |
| 5 | No session overlap between train/val/test, val subset of Lobby 1, test exactly Lobby 2 | PASS |
| 6 | **Lobby 2 never used for model selection, threshold selection, feature selection, or hyperparameter tuning** | PASS as of section 13 (resolved) / section 14 (classification threshold also now selected Lobby-1-only) — **note:** this was violated once, early in the project, for the orientation-drop threshold (section 11's honest disclosure); it was corrected via a full Lobby-1-only CV redo that independently reproduced the same choice, and the classification threshold added in section 14 was selected correctly from the start. |

All six checks pass under the final, frozen methodology. Item 6's note is kept rather than deleted, since the project's record intentionally preserves the disclosed mistake and its fix rather than erasing it.

## 23. Complete dataset summary table

Only numbers directly computed from the actual files are included; anything not reliably available is marked, not guessed.

| Field | Value |
|---|---|
| Dataset name | PAR-D / Shutter Interaction Dataset (Yale IMG, ICMI 2024) |
| Locations | Lobby 1, Lobby 2 (two distinct physical deployments of the same robot) |
| Sampling rate | 5 Hz |
| Main target | `future_interaction` (binary, anticipatory) |
| Positive meaning | Person is about to begin interacting with the robot |
| Negative meaning | No interaction imminent |
| Rows (full cleaned dataset, both lobbies) | 111,161 |
| Tracked (seq_id, pid) units, full dataset | 1,817 |
| Overall positive rate | ~4.84% |
| Lobby 1 sessions | 240 total -- 192 train + 48 validation (session-level split) |
| Lobby 2 sessions | 498 (held-out test, entirely separate from Lobby 1) |
| Final Lobby-2 windows (0.5s, fused_refined) | 55,042 |
| Final Lobby-2 positive windows | 2,664 (4.84%) |
| Track retention at 0.5s window | L1: 90.8% of tracks retained, L2: 92.6% retained |
| Track retention at 4.0s window (for comparison) | L1: 57.6% retained, L2: 39.7% retained -- longer windows keep fewer usable tracks |
| Number of unique people | **Requires dataset audit / not reliably available.** Person IDs (`pid`) behave as per-session counters (94% of IDs appear in exactly one session, ID ranges don't overlap across consecutive sessions) rather than persistent identities, so a "number of unique people" figure cannot be stated with confidence from this field. This is why the project's primary protocol is cross-location (train/test split by physical location), not subject-disjoint. |
| Number of interaction / non-interaction scenarios | Not separately labeled at the session level in the source files beyond the frame-level `future_interaction` target; frame-level positive/negative counts above are the reliable figures. |
| Feature modalities | Skeleton pose (Azure Kinect-derived joint positions/orientations), robot pose, human-robot relative position/orientation features. No RGB/depth images used or required -- skeleton tracking is already a compact, privacy-preserving representation of body pose, and the prediction task (anticipating approach behavior) does not need pixel-level appearance information. |
| Train/val/test organization | Lobby 1 -> session-level 80/20-ish split into train (192 sessions) / validation (48 sessions); Lobby 2 -> held out entirely as a separate physical deployment, touched once for final evaluation. |

"What skeleton data means" and "what relative human-robot features mean," in one line each: skeleton data is a set of estimated 3D joint positions/orientations for each tracked person per frame (no images, just coordinates); relative features re-express some of those positions relative to the robot's own position (e.g. distance from a joint to the robot base), which is what lets the "fused" feature group describe how a person relates to the robot rather than just where they are in the room.
"""

with open(path, "a") as f:
    f.write(addition)
print("appended", len(addition), "chars")
