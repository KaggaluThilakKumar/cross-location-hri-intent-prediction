# Phase 8 — Lobby-1-Only Pruning-Threshold Selection and Selection-Bias Investigation

**Date:** 2026-11-18
**Status:** VERIFIED — experiment completed, 250/250 runs succeeded, all
aggregates independently recomputed from raw per-fold records.

---

## 1. Why this experiment exists

The frozen configuration prunes features using an orientation-pruning
threshold of **0.6** on the `lobby_shift` statistic, retaining 351 of 384 base
features. That value was originally chosen during an earlier exploratory stage
**in which Lobby 2 cross-location F1 had already been examined** — a held-out
test location influencing a feature-selection decision.

This phase re-runs that one decision under a protocol that reads no Lobby 2
label, prediction or evaluation metric, and asks a single question:

> **Would the threshold 0.6 independently have been selected using Lobby 1
> alone?**

### What this experiment does not do

It **does not eliminate the historical selection bias.** The frozen Candidate B
model was trained once, in the past, under the original Lobby-2-informed
procedure. Nothing run here can undo that, and nothing in this report should
be read as rewriting the original experiment as if it had been
leakage-controlled. This is a **new, separate experiment** that supplies
additional evidence about how much the original decision actually depended on
having seen Lobby 2.

---

## 2. A structural caveat that cannot be engineered away

`lobby_shift` is defined in the project's own records as

> "the standardized mean difference of each feature's distribution between
> Lobby 1 and Lobby 2"

(`historical_experiment_archive/phase2_feature_recovery/validate_fused_refined.py`,
line 179).

**The pruning criterion is therefore computed from Lobby 2 data by
construction and cannot be made Lobby-1-only by any re-run.** What this phase
controls is the *threshold value* applied to that statistic — which is the
decision that was originally made by inspecting Lobby 2 F1.

| | Original procedure | This procedure |
|---|---|---|
| Statistic thresholded | `lobby_shift` (L1-vs-L2 covariates) | `lobby_shift` (L1-vs-L2 covariates) |
| How the threshold value was chosen | **Lobby 2 labels and F1** | **Lobby 1 labels and F1 only** |

This is a strictly weaker use of Lobby 2 — unlabelled covariate distributions,
no labels, no predictions, no metrics — not an absence of it. The distinction
is preserved everywhere in this report.

---

## 3. Methodology

### 3.1 Pre-registered selection rule

Fixed **before any result was inspected**: the threshold maximising mean
positive-class F1 across 5-fold session-level cross-validation within Lobby 1,
at decision probability 0.5, with `random_state=42` — identical to the
historical protocol in
`historical_experiment_archive/scripts/cv_threshold_check.py`.

Secondary analyses (robustness only, never the selector): the same sweep
across five seeds, and the same folds scored at decision probability 0.4.

### 3.2 Protocol

| Item | Value |
|---|---|
| Data | Lobby 1 only, from `outputs/cleaned_data.parquet` (53,709 rows) |
| Windows | 52,587 windows × up to 1,152 features |
| Split | `KFold(n_splits=5, shuffle=True, random_state=seed)` over sorted unique `seq_id` — **session level**, never row level |
| Observation window | 0.5 s (3 rows at 5 Hz) |
| Temporal representation | mean + std + delta |
| Classifier | `XGBClassifier`, 100 estimators, max_depth 6, lr 0.1, `logloss` |
| `scale_pos_weight` | n_neg / n_pos on each training fold |
| Seeds | 42, 123, 2024, 3407, 9999 (the project's existing seed set) |
| Thresholds | 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, and no pruning |
| Total fits | **250** (10 thresholds × 5 seeds × 5 folds) |
| Runtime | 57.6 min; 0 failed runs; 0 NaN metric values |

### 3.3 Feature-construction faithfulness — VERIFIED

Windows were rebuilt from `cleaned_data.parquet` over the full 384-feature
space, then subset per threshold. To prove the rebuild is the *same*
construction the frozen pipeline used, the 1,053 frozen columns were compared
against the cached `fused_refined_0.5s_l1_window.parquet`:

| Check | Result |
|---|---|
| Window count | 52,587 = 52,587 |
| Labels, row for row | identical |
| 1,053-feature matrix | **max abs difference = 0.0 — bit-identical** |
| `shift <= 0.6` reproduces the frozen 351 names | exact match, same order |

### 3.4 Lobby-2 isolation — VERIFIED by source audit

Every data read performed by the sweep script:

| Read | Content | Lobby 2 exposure |
|---|---|---|
| `feature_sets.json` | 384 feature **names** | none |
| `feature_diagnostics_v2.csv` | `target_corr_L1`, `lobby_shift`, `group` | `lobby_shift` only — unlabelled covariates |
| `fused_refined_reconstructed.json` | feature names | none |
| `cleaned_data.parquet` | filtered to `source_lobby == "lobby_1"` | none |
| cached L1 windows | Lobby 1 only, faithfulness check only | none |

No read of `lobby2_test_predictions.csv`, no `test_seq_ids`, no Lobby 2
labels, predictions or metrics. The diagnostics file carries no Lobby-2
target-derived column.

---

## 4. Results

### 4.1 Across-seed means (25 seed × fold cells per threshold)

| Threshold | Base features | Mean CV F1 @ p=0.5 | SD | SEM | Mean CV F1 @ p=0.4 |
|---|---:|---:|---:|---:|---:|
| 0.5 | 340 | **0.3896** | 0.0877 | 0.0175 | 0.3910 |
| **0.6 (frozen)** | **351** | **0.3880** | 0.0885 | 0.0177 | **0.3925** |
| 1.0 | 379 | 0.3870 | 0.0838 | 0.0168 | 0.3887 |
| 0.7 | 367 | 0.3860 | 0.0874 | 0.0175 | 0.3872 |
| 0.4 | 302 | 0.3842 | 0.0873 | 0.0175 | 0.3862 |
| 0.8 | 374 | 0.3840 | 0.0894 | 0.0179 | 0.3864 |
| none | 384 | 0.3830 | 0.0834 | 0.0167 | 0.3883 |
| 0.9 | 376 | 0.3814 | 0.0855 | 0.0171 | 0.3853 |
| 0.3 | 254 | 0.3231 | 0.0795 | 0.0159 | 0.3234 |
| 0.2 | 190 | 0.3007 | 0.0776 | 0.0155 | 0.2923 |

**Table P8.1.** Independently recomputed from the 250-row per-fold table.

Two facts sit side by side and both must be reported:

- On the pre-registered selector (p = 0.5), **0.6 is not the argmax** — 0.5 is,
  and 0.6 ranks **2nd of 10**, behind by **0.0016** F1.
- At the **frozen operating point** (p = 0.4, the project's actual decision
  threshold), **0.6 ranks 1st of 10** at 0.3925.

### 4.2 Stage A (pre-registered, seed 42 alone)

On seed 42 alone, 0.6 ranked **4th** (0.3865) behind 0.5 (0.3891), no pruning
(0.3886) and 0.7 (0.3867) — a gap of 0.0026. Adding four more seeds moved 0.6
from 4th to 2nd, which is itself evidence that single-seed rankings in this
band are noise.

### 4.3 Rank stability across seeds

| Threshold | seed 42 | 123 | 2024 | 3407 | 9999 |
|---|---:|---:|---:|---:|---:|
| 0.4 | 5 | **1** | 8 | 7 | 7 |
| 0.5 | **1** | 3 | 6 | **1** | **1** |
| **0.6** | 4 | 2 | 2 | 3 | 8 |
| 0.7 | 3 | 5 | 5 | 5 | 3 |
| 0.8 | 7 | 7 | **1** | 6 | 5 |
| 1.0 | 8 | 4 | 3 | 2 | 2 |
| none | 2 | 6 | 7 | 8 | 4 |
| 0.3 | 10 | 9 | 9 | 9 | 9 |
| 0.2 | 9 | 10 | 10 | 10 | 10 |

**Table P8.2.** Rank within each seed (1 = best).

**Three different thresholds win across five seeds** (0.5, 0.4, 0.8).
Kendall's W = **0.5985**. The stable part of the ranking is that 0.2 and 0.3
are always last — *not* which threshold is first.

### 4.4 Paired comparisons against 0.6

Same seed and fold, 25 matched pairs, paired *t*-test and Wilcoxon
signed-rank, Holm-Bonferroni corrected across the nine comparisons.

| Threshold | Mean diff vs 0.6 | 95 % CI | Wins/25 | Cohen's *d*_z | *p* (t) | *p* Holm (t) | *p* Holm (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| 0.5 | +0.0016 | [−0.0053, +0.0085] | 11 | 0.10 | 0.639 | 1.000 | 1.000 | no |
| 1.0 | −0.0010 | [−0.0110, +0.0091] | 12 | −0.04 | 0.845 | 1.000 | 1.000 | no |
| 0.7 | −0.0020 | [−0.0102, +0.0062] | 10 | −0.10 | 0.621 | 1.000 | 0.705 | no |
| 0.4 | −0.0038 | [−0.0139, +0.0064] | 12 | −0.15 | 0.450 | 1.000 | 1.000 | no |
| 0.8 | −0.0040 | [−0.0143, +0.0063] | 7 | −0.16 | 0.431 | 1.000 | 0.542 | no |
| none | −0.0050 | [−0.0170, +0.0069] | 11 | −0.17 | 0.394 | 1.000 | 1.000 | no |
| 0.9 | −0.0066 | [−0.0150, +0.0018] | 11 | −0.33 | 0.117 | 0.818 | 0.528 | no |
| 0.3 | −0.0649 | [−0.0894, −0.0403] | 5 | −1.09 | <0.0001 | **0.0001** | **0.0003** | **yes** |
| 0.2 | −0.0873 | [−0.1050, −0.0696] | 0 | −2.04 | <0.0001 | **0.0000** | **0.0000** | **yes** |

**Table P8.3.** Every confidence interval for thresholds 0.4–1.0 and no
pruning **crosses zero**. Only the two aggressive thresholds differ from 0.6,
and both are **worse**.

### 4.5 Variability context

| Quantity | Value |
|---|---:|
| Mean within-seed fold-to-fold SD | 0.0874 |
| Mean between-seed SD of CV means | 0.0182 |
| Spread across the top 4 thresholds | 0.0036 |
| **Ratio (fold SD ÷ top-4 spread)** | **24.4×** |
| Spread across all 8 non-aggressive thresholds | 0.0082 |

The fold-to-fold noise is roughly **24 times** the entire spread among the top
four thresholds. No experiment at this sample size could separate them.

---

## 5. Conclusion

Of the four candidate conclusions, the evidence supports **A, qualified by
C**:

> **A. Threshold 0.6 is consistently competitive with the best Lobby-1-only
> alternatives** — and **C. the thresholds in the range 0.4 to no-pruning are
> statistically and practically indistinguishable** on the available Lobby 1
> data.

The evidence:

1. **0.6 is never significantly worse than any alternative.** All nine
   Holm-corrected paired tests against 0.6 are non-significant for every
   threshold from 0.4 upward; every 95 % CI crosses zero; the largest effect
   size among them is *d*_z = −0.33.
2. **0.6 is significantly better than aggressive pruning.** Versus 0.3
   (*d*_z = −1.09, *p*_Holm = 0.0001) and 0.2 (*d*_z = −2.04,
   *p*_Holm < 0.0001). The decision that *does* matter — do not prune
   aggressively — is supported by Lobby 1 alone.
3. **0.6 ranks 2nd of 10 on the selector metric and 1st of 10 at the frozen
   operating point** (p = 0.4).
4. **But 0.6 is not the argmax of the pre-registered rule.** A strict
   argmax-on-seed-42 rule would have selected 0.5. That difference (0.0016 to
   0.0026 F1) is 24× smaller than the fold-to-fold noise and is not
   statistically distinguishable from zero.
5. **The argmax itself is unstable.** Three different thresholds win across
   five seeds, so "which threshold is best" is not a quantity this dataset can
   estimate.

### What this does and does not license

**Supported:** the Lobby-1-only evidence is *consistent with* the frozen choice
of 0.6. Had the original decision been made under this protocol, 0.6 would
have been a defensible selection — it is within noise of the best, and it is
significantly better than the alternatives that genuinely differ.

**Not supported:** the claim that 0.6 was *the* Lobby-1-optimal value. It was
not the argmax. And emphatically **not supported** is any claim that the
historical selection bias has been removed — see Section 6.

---

## 6. Remaining limitations

1. **The historical selection bias is not eliminated.** The frozen Candidate B
   model was trained under the original, Lobby-2-informed procedure. This
   phase provides *post-hoc corroborating evidence* that the value chosen
   happens to be defensible on Lobby 1; it does not retroactively change how
   that value was chosen, and the project continues to disclose the original
   procedure.
2. **The pruning criterion still uses Lobby 2 covariates.** `lobby_shift` is a
   between-lobby statistic by definition (Section 2). Only the threshold value
   is leakage-controlled.
3. **A single CV protocol, one dataset.** The conclusion that thresholds
   0.4–1.0 are indistinguishable is a statement about this dataset at this
   sample size, not a general claim.
4. **PR-AUC and ROC-AUC were not recorded** by the sweep. The pre-registered
   selector is positive-class F1, matching the historical protocol; adding
   threshold-independent metrics would require re-running all 250 fits. This
   is **PENDING**, not done, and no PR-AUC or ROC-AUC figure for the sweep
   appears anywhere in this project.
5. **Feature-count provenance differs slightly from the historical record.**
   The historical `cv_threshold_results.csv` lists `fused_t0.4` with 307
   features; rebuilding from `feature_diagnostics_v2.csv` at `shift <= 0.4`
   gives 302. The historical feature-list for that run no longer exists, so
   the 5-feature difference cannot be reconciled. This phase uses the
   diagnostics file consistently for every threshold, so comparisons *within*
   this phase are internally consistent.
6. **No new candidate was created and no additional Lobby 2 evaluation was
   run** — see Section 7.

---

## 7. Decision: no new candidate, no further Lobby 2 evaluation

A separate experimental candidate would be justified if the Lobby-1-only
procedure had identified a threshold that genuinely outperforms 0.6. It did
not: no alternative is significantly better, every CI crosses zero, and the
argmax changes with the seed.

Evaluating threshold 0.5 on Lobby 2 would therefore mean **spending a third
scored pass over the held-out location to chase a 0.0016 F1 difference that is
statistically indistinguishable from zero** — precisely the kind of
unjustified test-set consumption this investigation exists to guard against.
It was not run.

The evaluation script `evaluate_lobby1_selected_candidate.py` is preserved so
the pass *can* be run deliberately if a future reviewer wants it. It reads the
selected threshold from the sweep report, trains on the 192 Lobby 1 training
sessions with the frozen hyperparameters, scores Lobby 2 once at the frozen
0.4 decision threshold, records its own provenance, and verifies the frozen
artifacts are untouched. Running it would be **Lobby 2 touch number 3** and
must be disclosed as such.

### Lobby 2 exposure ledger

| # | Event | Lobby 2 information used |
|---|---|---|
| 1 | Earlier exploratory stage | **Labels and F1** — this is the disclosed selection bias |
| 2 | Frozen evaluation, 2026-10-05 | One scored pass after freezing |
| — | Phase 8 (this experiment) | **None** — Lobby 1 labels only; `lobby_shift` covariates only |
| 3 | *Not run* — candidate evaluation | would be one further scored pass |

---

## 8. Frozen-artifact integrity — VERIFIED

Checked after the sweep completed:

| Artifact | SHA-256 (first 16) | Unchanged |
|---|---|---|
| `fused_refined_0.5s_XGBoost.joblib` | `18b722f0a4a877f6…` | yes |
| `lobby2_test_predictions.csv` | `ac1f001871f58abf…` | yes |
| `final_frozen_config.json` | `1cc657b11f56e39e…` | yes |
| `fused_refined_reconstructed.json` | `4db4e3009facd20d…` | yes |
| `run_frozen_evaluation_predictions.csv` | `7044820944041b25…` | yes |

The frozen model, its predictions, its configuration, the 0.4 classification
threshold and the reported Lobby 2 results are all unchanged. The pruning
threshold (0.6) and the classification probability threshold (0.4) remain
distinct parameters throughout.

---

## 9. Reproducibility artifacts

All in `historical_experiment_archive/phase8_lobby1_only_pruning_sweep/`:

| File | Contents |
|---|---|
| `lobby1_only_pruning_sweep.py` | The sweep (pre-registered rule in its docstring) |
| `analyze_lobby1_pruning_sweep.py` | Independent statistical analysis |
| `evaluate_lobby1_selected_candidate.py` | Candidate evaluation script — **not run** |
| `make_phase8_figures.py` | Figure generator |
| `lobby1_pruning_sweep_folds.csv` | **Raw** 250 per-fold records |
| `lobby1_pruning_sweep_summary.csv` | 50 per-(threshold, seed) summaries |
| `lobby1_pruning_sweep_across_seeds.csv` | Across-seed aggregates |
| `lobby1_pruning_sweep_report.json` | Protocol, checks, selection outcome |
| `analysis_threshold_aggregates.csv` | Recomputed aggregates |
| `analysis_per_seed_means.csv`, `analysis_per_seed_ranks.csv` | Per-seed detail |
| `analysis_paired_comparisons.csv` | Paired tests with CIs and Holm correction |
| `analysis_report.json` | Full machine-readable analysis |
| `stage_a_primary_seed/` | Stage A outputs, preserved separately |
| `stage_a_run_log.txt`, `stage_b_run_log.txt` | Execution logs |
| `figures/` | Four figures |

### Reproduction

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML"; .\.venv\Scripts\python.exe lobby1_only_pruning_sweep.py --stage b
```

```powershell
.\.venv\Scripts\python.exe analyze_lobby1_pruning_sweep.py
```

Requires `outputs/cleaned_data.parquet` and, for the faithfulness check,
`historical_experiment_archive/cached_data/fused_refined_0.5s_l1_window.parquet`.
Runtime ≈ 58 min for the sweep.
