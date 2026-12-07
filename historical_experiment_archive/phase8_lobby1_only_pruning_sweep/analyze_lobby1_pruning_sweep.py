r"""
Statistical analysis of the Lobby-1-only orientation-pruning threshold sweep.

Reads ONLY the raw per-fold records written by
``lobby1_only_pruning_sweep.py`` and recomputes every aggregate from them, so
the summary statistics are independently derived rather than trusted.

The question under test is narrow:

    Would the frozen orientation-pruning threshold of 0.6 independently have
    been selected using Lobby 1 alone?

and the analysis is built to be able to answer "the data cannot tell them
apart", which is a legitimate outcome and not a failure.

Methods
-------
* Per-threshold aggregates recomputed from the fold table.
* Rank of every threshold within every seed, plus rank stability.
* **Paired** comparisons of 0.6 against each alternative on the *same*
  (seed, fold) cells -- 25 matched pairs -- using a paired t-test and a
  Wilcoxon signed-rank test, with a 95 % confidence interval on the mean
  paired difference.
* Holm-Bonferroni correction across the nine comparisons, because nine tests
  against one reference inflates the family-wise error rate.
* A practical-significance check: the mean paired difference expressed as a
  fraction of the observed fold-to-fold standard deviation.

No significance claim is made without a test, and no test is reported without
its correction.

Usage
-----
    .\.venv\Scripts\python.exe analyze_lobby1_pruning_sweep.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
SWEEP = ROOT / "outputs_lobby1_pruning_sweep"
FOLDS = SWEEP / "lobby1_pruning_sweep_folds.csv"
OUT = SWEEP

REFERENCE = "0.6"          # the frozen pruning threshold
SELECTOR_METRIC = "f1_p05"  # the pre-registered selector
ALPHA = 0.05


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def main() -> int:
    if not FOLDS.exists():
        print(f"ERROR: {FOLDS} not found.")
        return 1

    folds = pd.read_csv(FOLDS)
    print("=" * 78)
    print("STATISTICAL ANALYSIS — Lobby-1-only pruning-threshold sweep")
    print("=" * 78)

    # ---- 1. completeness -------------------------------------------------
    thresholds = list(dict.fromkeys(folds.threshold))
    seeds = sorted(folds.seed.unique())
    n_folds = sorted(folds.fold.unique())
    counts = folds.groupby(["threshold", "seed"]).size()
    expected = len(n_folds)
    incomplete = counts[counts != expected]

    print(f"\n[1] Completeness")
    print(f"    thresholds : {len(thresholds)}  {thresholds}")
    print(f"    seeds      : {len(seeds)}  {seeds}")
    print(f"    folds/cell : {expected}  {n_folds}")
    print(f"    rows       : {len(folds)}  (expected "
          f"{len(thresholds) * len(seeds) * expected})")
    complete = len(incomplete) == 0 and len(folds) == len(thresholds) * len(seeds) * expected
    print(f"    complete   : {'YES' if complete else 'NO'}")
    if not complete:
        print(f"    incomplete cells:\n{incomplete}")
    nan_rows = int(folds[SELECTOR_METRIC].isna().sum())
    print(f"    NaN {SELECTOR_METRIC} values: {nan_rows}")

    # ---- 2. aggregates recomputed from raw ------------------------------
    print(f"\n[2] Per-threshold aggregates, recomputed from the raw fold table")
    agg = (folds.groupby(["threshold", "n_base_features"], sort=False)
           .agg(mean_f1_p05=("f1_p05", "mean"),
                sd_f1_p05=("f1_p05", "std"),
                mean_f1_p04=("f1_p04", "mean"),
                sd_f1_p04=("f1_p04", "std"),
                mean_precision_p05=("precision_p05", "mean"),
                mean_recall_p05=("recall_p05", "mean"),
                n=("f1_p05", "size"))
           .reset_index()
           .sort_values("mean_f1_p05", ascending=False))
    agg["sem_f1_p05"] = agg.sd_f1_p05 / np.sqrt(agg.n)
    show = agg.copy()
    for c in ["mean_f1_p05", "sd_f1_p05", "sem_f1_p05", "mean_f1_p04",
              "mean_precision_p05", "mean_recall_p05"]:
        show[c] = show[c].round(4)
    print(show[["threshold", "n_base_features", "mean_f1_p05", "sd_f1_p05",
                "sem_f1_p05", "mean_f1_p04", "mean_precision_p05",
                "mean_recall_p05", "n"]].to_string(index=False))
    agg.to_csv(OUT / "analysis_threshold_aggregates.csv", index=False)

    best = agg.iloc[0]
    ref_row = agg[agg.threshold == REFERENCE].iloc[0]
    print(f"\n    Best mean F1 : {best.threshold} = {best.mean_f1_p05:.4f}")
    print(f"    Threshold {REFERENCE}  : {ref_row.mean_f1_p05:.4f}  "
          f"(rank {int(agg.reset_index().index[agg.threshold.values == REFERENCE][0]) + 1} of {len(agg)})")

    # ---- 3. per-seed means and rank stability ---------------------------
    print(f"\n[3] Per-seed mean F1@0.5, and the rank of each threshold within each seed")
    per_seed = (folds.groupby(["threshold", "seed"])[SELECTOR_METRIC]
                .mean().unstack("seed"))
    per_seed = per_seed.loc[[t for t in thresholds if t in per_seed.index]]
    print(per_seed.round(4).to_string())
    per_seed.to_csv(OUT / "analysis_per_seed_means.csv")

    ranks = per_seed.rank(ascending=False, axis=0).astype(int)
    print(f"\n    Rank within each seed (1 = best):")
    print(ranks.to_string())
    ranks.to_csv(OUT / "analysis_per_seed_ranks.csv")

    winners = per_seed.idxmax(axis=0).to_dict()
    print(f"\n    Winning threshold per seed: {winners}")
    n_distinct_winners = len(set(winners.values()))
    ref_ranks = ranks.loc[REFERENCE].tolist()
    print(f"    Distinct winners across {len(seeds)} seeds: {n_distinct_winners}")
    print(f"    Rank of {REFERENCE} per seed: {ref_ranks} "
          f"(best {min(ref_ranks)}, worst {max(ref_ranks)})")
    print(f"    {REFERENCE} in top 3 for {sum(r <= 3 for r in ref_ranks)}/{len(seeds)} seeds")

    # Kendall's W on the rank matrix: 1 = seeds agree perfectly, 0 = no agreement
    r = ranks.to_numpy(dtype=float)
    k, n_items = r.shape[1], r.shape[0]
    Rsum = r.sum(axis=1)
    S = float(((Rsum - Rsum.mean()) ** 2).sum())
    W = 12 * S / (k ** 2 * (n_items ** 3 - n_items))
    print(f"    Kendall's W (agreement of the ranking across seeds): {W:.3f}")

    # ---- 4. paired comparisons against the reference --------------------
    print(f"\n[4] Paired comparisons against threshold {REFERENCE} "
          f"(same seed and fold, {len(seeds) * expected} matched pairs)")
    key = ["seed", "fold"]
    ref = (folds[folds.threshold == REFERENCE]
           .set_index(key)[SELECTOR_METRIC].rename("ref"))

    rows, pvals_t, pvals_w = [], [], []
    for t in thresholds:
        if t == REFERENCE:
            continue
        alt = (folds[folds.threshold == t].set_index(key)[SELECTOR_METRIC]
               .rename("alt"))
        both = pd.concat([ref, alt], axis=1).dropna()
        d = (both.alt - both.ref).to_numpy()
        n = len(d)
        mean_d = float(d.mean())
        sd_d = float(d.std(ddof=1))
        sem = sd_d / np.sqrt(n)
        tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
        ci = (mean_d - tcrit * sem, mean_d + tcrit * sem)
        t_stat, p_t = stats.ttest_rel(both.alt, both.ref)
        try:
            _, p_w = stats.wilcoxon(both.alt, both.ref)
        except ValueError:
            p_w = float("nan")
        pooled_fold_sd = float(
            folds[folds.threshold.isin([t, REFERENCE])][SELECTOR_METRIC].std(ddof=1))
        rows.append({
            "threshold": t,
            "n_pairs": n,
            "mean_diff_vs_ref": round(mean_d, 5),
            "sd_diff": round(sd_d, 5),
            "ci95_low": round(ci[0], 5),
            "ci95_high": round(ci[1], 5),
            "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
            "wins_vs_ref": int((d > 0).sum()),
            "t_stat": round(float(t_stat), 4),
            "p_paired_t": float(p_t),
            "p_wilcoxon": float(p_w),
            "cohens_dz": round(mean_d / sd_d, 4) if sd_d else np.nan,
            "mean_diff_over_fold_sd": round(abs(mean_d) / pooled_fold_sd, 4),
        })
        pvals_t.append(float(p_t))
        pvals_w.append(float(p_w))

    cmp = pd.DataFrame(rows)
    cmp["p_t_holm"] = holm(pvals_t)
    cmp["p_wilcoxon_holm"] = holm(
        [p if p == p else 1.0 for p in pvals_w])
    cmp["significant_holm_0.05"] = (cmp.p_t_holm < ALPHA) & (cmp.p_wilcoxon_holm < ALPHA)
    cmp = cmp.sort_values("mean_diff_vs_ref", ascending=False)
    disp = cmp.copy()
    for c in ["p_paired_t", "p_wilcoxon", "p_t_holm", "p_wilcoxon_holm"]:
        disp[c] = disp[c].map(lambda v: f"{v:.4f}")
    print(disp[["threshold", "n_pairs", "mean_diff_vs_ref", "ci95_low",
                "ci95_high", "wins_vs_ref", "cohens_dz", "p_paired_t",
                "p_t_holm", "p_wilcoxon_holm",
                "significant_holm_0.05"]].to_string(index=False))
    cmp.to_csv(OUT / "analysis_paired_comparisons.csv", index=False)

    n_sig = int(cmp["significant_holm_0.05"].sum())
    better = cmp[(cmp["significant_holm_0.05"]) & (cmp["mean_diff_vs_ref"] > 0)]
    worse = cmp[(cmp["significant_holm_0.05"]) & (cmp["mean_diff_vs_ref"] < 0)]

    # ---- 5. variability context ------------------------------------------
    print(f"\n[5] Variability context")
    within = folds.groupby(["threshold", "seed"])[SELECTOR_METRIC].std(ddof=1).mean()
    between = per_seed.std(axis=1, ddof=1).mean()
    spread_top = float(agg.mean_f1_p05.iloc[0] - agg.mean_f1_p05.iloc[3])
    print(f"    mean within-seed fold-to-fold SD : {within:.4f}")
    print(f"    mean between-seed SD of CV means : {between:.4f}")
    print(f"    spread across the top 4 thresholds: {spread_top:.4f}")
    print(f"    ratio (fold SD / top-4 spread)    : "
          f"{within / spread_top:.1f}x" if spread_top else "")
    largest = cmp["mean_diff_vs_ref"].abs().max()
    print(f"    largest |mean difference| vs {REFERENCE}: {largest:.4f}")

    # ---- 6. conclusion ----------------------------------------------------
    print(f"\n[6] Conclusion")
    if n_sig == 0:
        verdict = "C"
        text = (f"No alternative threshold differs from {REFERENCE} at the "
                f"Holm-corrected 5 % level on paired (seed, fold) cells. The "
                f"thresholds in the tested range are statistically and "
                f"practically indistinguishable on Lobby 1 data.")
    elif len(better) and not len(worse):
        verdict = "B"
        text = (f"{len(better)} threshold(s) are significantly better than "
                f"{REFERENCE} after Holm correction: "
                f"{better.threshold.tolist()}.")
    elif len(worse) and not len(better):
        verdict = "A"
        text = (f"{REFERENCE} is significantly better than "
                f"{worse.threshold.tolist()} and not significantly worse than "
                f"any alternative, so it is consistently competitive.")
    else:
        verdict = "A/B mixed"
        text = (f"Mixed: better than {worse.threshold.tolist()}, worse than "
                f"{better.threshold.tolist()}.")
    print(f"    VERDICT {verdict}: {text}")

    reselected = str(best.threshold) == REFERENCE
    print(f"    Argmax of mean F1 is {best.threshold}; "
          f"{REFERENCE} {'IS' if reselected else 'is NOT'} the argmax.")

    report = {
        "analysis": "Lobby-1-only pruning-threshold sweep — statistical analysis",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": str(FOLDS),
        "selector_metric": SELECTOR_METRIC,
        "reference_threshold": REFERENCE,
        "completeness": {
            "thresholds": thresholds, "seeds": [int(s) for s in seeds],
            "folds_per_cell": int(expected), "rows": int(len(folds)),
            "expected_rows": int(len(thresholds) * len(seeds) * expected),
            "complete": bool(complete), "nan_selector_values": nan_rows,
        },
        "aggregates": json.loads(agg.round(6).to_json(orient="records")),
        "per_seed_means": json.loads(per_seed.round(6).to_json()),
        "per_seed_ranks": json.loads(ranks.to_json()),
        "rank_stability": {
            "winner_per_seed": {str(k): v for k, v in winners.items()},
            "n_distinct_winners": int(n_distinct_winners),
            "reference_ranks": [int(x) for x in ref_ranks],
            "kendalls_w": round(float(W), 4),
        },
        "paired_comparisons": json.loads(cmp.round(6).to_json(orient="records")),
        "variability": {
            "mean_within_seed_fold_sd": round(float(within), 5),
            "mean_between_seed_sd": round(float(between), 5),
            "top4_spread": round(spread_top, 5),
            "largest_abs_mean_diff_vs_reference": round(float(largest), 5),
        },
        "conclusion": {
            "verdict": verdict,
            "text": text,
            "argmax_threshold": str(best.threshold),
            "reference_is_argmax": bool(reselected),
            "n_significant_after_holm": n_sig,
        },
        "caveats": [
            "The lobby_shift statistic being thresholded is itself a "
            "Lobby-1-vs-Lobby-2 covariate comparison, so the pruning CRITERION "
            "is not Lobby-1-only by construction. Only the THRESHOLD VALUE "
            "selection is leakage-controlled here.",
            "This experiment cannot and does not eliminate the historical "
            "selection bias; the frozen model was trained under the original "
            "Lobby-2-informed procedure.",
            "PR-AUC and ROC-AUC were not recorded by the sweep; the "
            "pre-registered selector is positive-class F1, matching the "
            "historical protocol.",
        ],
    }
    (OUT / "analysis_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT / 'analysis_report.json'} and four CSVs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
