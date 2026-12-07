"""
Verification suite for the demonstration application.

Covers the eleven checks required of the demo:

  1.  Streamlit is installed and the app module imports cleanly.
  2.  The frozen model loads.
  3.  The datasets load.
  4.  The correct model and feature list are in use.
  5.  Multiple sample predictions work.
  6.  The positive-class probability is extracted correctly.
  7.  Threshold 0.4 is applied correctly.
  8.  TP/TN/FP/FN classification is correct.
  9.  Aggregate metrics match the frozen evaluation.
  10. Sample predictions match the stored frozen predictions.
  11. No original research file was modified (SHA-256 before/after).

Run:
    python test_demo.py
Exit code 0 = all checks passed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    DECISION_THRESHOLD,
    FEATURE_RECOVERY_PATH,
    FROZEN_CONFIG_PATH,
    FROZEN_PREDICTIONS_CSV,
    LOBBY2_FULL_PARQUET,
    MODEL_PATH,
    N_BASE_FEATURES,
    N_INPUT_FEATURES,
    PHASE3_PREDICTIONS_CSV,
    REFERENCE_CONFUSION,
    REFERENCE_METRICS,
    REFERENCE_N_SAMPLES,
    TARGET_COLUMN,
)
from model_loader import (  # noqa: E402
    load_frozen_model,
    load_predictions_slim,
    load_sample_bundle,
    validate_dataframe,
)
from prediction import (  # noqa: E402
    apply_threshold,
    compute_metrics,
    confusion_cell,
    predict_proba,
    predict_sample,
    sample_feature_table,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(passed), detail))
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}" + (f"\n         {detail}" if detail else ""))
    return bool(passed)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PROTECTED = [
    MODEL_PATH,
    FROZEN_PREDICTIONS_CSV,
    FROZEN_CONFIG_PATH,
    FEATURE_RECOVERY_PATH,
    PHASE3_PREDICTIONS_CSV,
    LOBBY2_FULL_PARQUET,
]


def main() -> int:
    print("=" * 74)
    print("DEMO VERIFICATION SUITE")
    print("=" * 74)

    # ---- integrity baseline ---------------------------------------------
    print("\n[0] Recording SHA-256 of protected research artifacts")
    before = {}
    for p in PROTECTED:
        if p.exists():
            before[p] = sha256(p)
            print(f"      {before[p][:16]}…  {p.name}")

    # ---- test 1 ----------------------------------------------------------
    print("\n[1] Streamlit availability and app import")
    try:
        import streamlit  # noqa: F401
        check("streamlit is importable", True, f"version {streamlit.__version__}")
    except Exception as exc:
        check("streamlit is importable", False, str(exc))

    try:
        import plotly  # noqa: F401
        check("plotly is importable", True, f"version {plotly.__version__}")
    except Exception as exc:
        check("plotly is importable", False, str(exc))

    for mod in ["config", "model_loader", "prediction", "visualization",
                "feature_semantics"]:
        try:
            __import__(mod)
            check(f"module `{mod}` imports", True)
        except Exception as exc:
            check(f"module `{mod}` imports", False, repr(exc))

    # ---- test 2 ----------------------------------------------------------
    print("\n[2] Frozen model loads")
    frozen = load_frozen_model()
    for name, ok, detail in frozen.checks:
        check(name, ok, detail)

    # ---- test 4 ----------------------------------------------------------
    print("\n[4] Correct model and feature list")
    check("Model path is the frozen Candidate-B artifact", MODEL_PATH.exists(),
          str(MODEL_PATH))
    check("Feature group recorded as 'fused_refined'",
          frozen.metadata["feature_group"] == "fused_refined",
          f"got {frozen.metadata['feature_group']!r}")
    check("Observation window recorded as 0.5s",
          frozen.metadata["window_name"] == "0.5s",
          f"got {frozen.metadata['window_name']!r}")
    check("Classifier recorded as XGBoost",
          frozen.metadata["classifier_name"] == "XGBoost",
          f"got {frozen.metadata['classifier_name']!r}")
    check(f"{N_BASE_FEATURES} base features recovered",
          len(frozen.base_features) == N_BASE_FEATURES,
          f"got {len(frozen.base_features)}")
    check(f"{N_INPUT_FEATURES} model input columns",
          frozen.n_features == N_INPUT_FEATURES, f"got {frozen.n_features}")
    hp = frozen.metadata
    check("Hyperparameters match the frozen configuration",
          hp["n_estimators"] == 100 and hp["max_depth"] == 6
          and abs(hp["learning_rate"] - 0.1) < 1e-12
          and hp["eval_metric"] == "logloss" and hp["random_state"] == 42,
          f"n_estimators={hp['n_estimators']}, max_depth={hp['max_depth']}, "
          f"lr={hp['learning_rate']}, eval_metric={hp['eval_metric']}, "
          f"seed={hp['random_state']}, scale_pos_weight="
          f"{float(hp['scale_pos_weight']):.6f}")

    # ---- test 3 ----------------------------------------------------------
    print("\n[3] Datasets load")
    samples, meta = load_sample_bundle()
    check("Demo sample bundle loads", len(samples) > 0,
          f"{len(samples)} rows x {samples.shape[1]} columns")
    preds = load_predictions_slim()
    check("Frozen prediction record loads",
          len(preds) == REFERENCE_N_SAMPLES, f"{len(preds):,} rows")
    for name, ok, detail in validate_dataframe(samples, frozen):
        check(name, ok, detail)

    # ---- test 6 ----------------------------------------------------------
    print("\n[6] Positive-class probability extraction")
    classes = np.asarray(frozen.metadata["classes_"])
    check("Positive-class index resolved from model.classes_, not hard-coded",
          classes[frozen.positive_class_index] == 1,
          f"classes_={classes.tolist()}, index={frozen.positive_class_index}")
    raw = frozen.model.predict_proba(samples.head(50)[frozen.feature_cols])
    extracted = predict_proba(frozen, samples.head(50))
    check("Extracted column equals predict_proba[:, index of class 1]",
          np.allclose(raw[:, frozen.positive_class_index], extracted))
    check("Probabilities lie in [0, 1]",
          bool((extracted >= 0).all() and (extracted <= 1).all()),
          f"range [{extracted.min():.6f}, {extracted.max():.6f}]")
    check("predict_proba rows sum to 1",
          np.allclose(raw.sum(axis=1), 1.0, atol=1e-6))
    model_pred = frozen.model.predict(samples.head(50)[frozen.feature_cols])
    check("Positive column is consistent with model.predict at p=0.5",
          np.array_equal(model_pred.astype(int), (extracted >= 0.5).astype(int)),
          "a mismatch here would indicate the wrong probability column")

    # ---- test 5 ----------------------------------------------------------
    print("\n[5] Multiple sample predictions")
    rng = np.random.default_rng(7)
    idxs = rng.choice(len(samples), size=25, replace=False)
    ok_all, details = True, []
    for i in idxs:
        r = predict_sample(frozen, samples, int(i), DECISION_THRESHOLD)
        ok_all &= (0.0 <= r.probability <= 1.0) and r.cell in {"TP", "TN", "FP", "FN"}
        details.append(r)
    check("25 individual sample predictions executed successfully", ok_all,
          f"cells observed: "
          f"{sorted({d.cell for d in details})}")
    tbl = sample_feature_table(frozen, samples, int(idxs[0]))
    check("Per-sample feature table has 351 rows x (mean, std, delta)",
          len(tbl) == N_BASE_FEATURES and
          {"mean", "std", "delta"}.issubset(tbl.columns),
          f"{len(tbl)} rows")

    # ---- test 7 ----------------------------------------------------------
    print("\n[7] Threshold 0.4 applied correctly")
    probe = np.array([0.0, 0.1, 0.39999, 0.4, 0.40001, 0.5, 1.0])
    expect = np.array([0, 0, 0, 1, 1, 1, 1])
    check("apply_threshold is p >= 0.4 (inclusive at the boundary)",
          np.array_equal(apply_threshold(probe, 0.4), expect),
          f"{probe.tolist()} -> {apply_threshold(probe, 0.4).tolist()}")
    live = predict_proba(frozen, samples)
    check("Thresholding the bundled samples agrees with recomputation",
          np.array_equal(apply_threshold(live, DECISION_THRESHOLD),
                         (live >= DECISION_THRESHOLD).astype(int)))

    # ---- test 8 ----------------------------------------------------------
    print("\n[8] Confusion-cell classification")
    cases = [(1, 1, "TP"), (0, 0, "TN"), (0, 1, "FP"), (1, 0, "FN")]
    check("confusion_cell is correct for all four combinations",
          all(confusion_cell(t, p) == e for t, p, e in cases),
          ", ".join(f"({t},{p})->{confusion_cell(t, p)}" for t, p, _ in cases))

    y_s = samples[TARGET_COLUMN].to_numpy().astype(int)
    pred_s = apply_threshold(live, DECISION_THRESHOLD)
    derived = np.array([confusion_cell(t, p) for t, p in zip(y_s, pred_s)])
    stored = samples["frozen_cell"].to_numpy()
    check("Live-derived cells match the cells recorded from frozen predictions",
          bool((derived == stored).all()),
          f"{int((derived == stored).sum())}/{len(derived)} agree")
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(y_s, pred_s, labels=[0, 1]).ravel()
    counts = {c: int((derived == c).sum()) for c in ["TN", "FP", "FN", "TP"]}
    check("Cell counts agree with sklearn's confusion_matrix",
          counts == {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
          f"{counts}")

    # ---- test 9 ----------------------------------------------------------
    print("\n[9] Aggregate metrics vs the frozen evaluation")
    y_all = preds[TARGET_COLUMN].to_numpy().astype(int)
    p_all = preds["y_prob"].to_numpy(dtype=float)
    agg = compute_metrics(y_all, p_all, DECISION_THRESHOLD)
    for key, ref in REFERENCE_METRICS.items():
        got = round(agg[key], 4)
        check(f"{key} = {ref:.4f}", abs(got - ref) < 1e-9,
              f"computed {agg[key]:.8f} -> {got:.4f}")
    for key, ref in REFERENCE_CONFUSION.items():
        check(f"{key.upper()} = {ref:,}", agg[key] == ref, f"computed {agg[key]:,}")
    check(f"Total evaluated samples = {REFERENCE_N_SAMPLES:,}",
          agg["n"] == REFERENCE_N_SAMPLES, f"computed {agg['n']:,}")

    # ---- test 10 ---------------------------------------------------------
    print("\n[10] Sample predictions vs stored frozen predictions")
    frozen_p = samples["frozen_y_prob"].to_numpy(dtype=float)
    diff = np.abs(live - frozen_p)
    check("Every bundled sample has a matching frozen reference probability",
          bool(np.isfinite(frozen_p).all()), f"{len(frozen_p)} rows")
    check("Max |live - frozen| probability difference < 1e-6",
          float(diff.max()) < 1e-6,
          f"max {diff.max():.6e}, mean {diff.mean():.6e}, "
          f"median {np.median(diff):.6e}")
    check("Thresholded decisions identical for 100% of bundled samples",
          bool((apply_threshold(live) == apply_threshold(frozen_p)).all()),
          f"{int((apply_threshold(live) == apply_threshold(frozen_p)).sum())}"
          f"/{len(live)} identical")

    if PHASE3_PREDICTIONS_CSV.exists():
        ph3 = pd.read_csv(PHASE3_PREDICTIONS_CSV)
        src = samples["source_row_index"].to_numpy()
        aligned_ids = (ph3["seq_id"].astype(str).to_numpy()[src]
                       == samples["seq_id"].astype(str).to_numpy()).all()
        check("Sample identifiers match the Phase 3 prediction record row-for-row",
              bool(aligned_ids))
        d3 = np.abs(live - ph3["y_prob"].to_numpy(dtype=float)[src])
        check("Max |live - Phase 3| probability difference < 1e-6",
              float(d3.max()) < 1e-6, f"max {d3.max():.6e}")

    # ---- test 11 ---------------------------------------------------------
    print("\n[11] Original research artifacts unmodified")
    for p, digest in before.items():
        after = sha256(p)
        check(f"SHA-256 unchanged: {p.name}", after == digest,
              f"{digest[:16]}… -> {after[:16]}…")

    # ---- summary ---------------------------------------------------------
    total = len(RESULTS)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("\n" + "=" * 74)
    print(f"RESULT: {passed}/{total} checks passed")
    print("=" * 74)
    failures = [n for n, ok, _ in RESULTS if not ok]
    if failures:
        print("\nFAILED CHECKS:")
        for n in failures:
            print(f"  - {n}")

    report = Path(__file__).resolve().parent / "test_results.json"
    with open(report, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "total": total,
                "passed": passed,
                "failed": total - passed,
                "environment": {
                    "python": sys.version.split()[0],
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                },
                "checks": [
                    {"name": n, "passed": ok, "detail": d} for n, ok, d in RESULTS
                ],
            },
            fh,
            indent=2,
        )
    print(f"\nWrote {report}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
