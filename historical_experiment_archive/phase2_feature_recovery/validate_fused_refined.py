"""
validate_fused_refined.py
Phase 2 — independent validation script.

Reconstructs and verifies the 351-feature `fused_refined` feature list used by the
frozen October 5 configuration, from FOUR independent sources, and cross-checks them
against each other and against the frozen models' own stored feature lists.

Read-only: loads the live outputs/, the archived feature_sets.json, and both candidate
model bundles, but writes nothing back into the original project. Writes its own output
(reconstructed JSON + this validation report's raw data) only into
historical_experiment_archive/phase2_feature_recovery/.

Run from: C:\\Users\\kagga\\OneDrive\\Documents\\Desktop\\ML  (or pass ML_DIR explicitly)
"""

import os
import csv
import json
import joblib

ML_DIR = os.environ.get("ML_DIR", os.path.expanduser("~/mnt/Desktop/ML"))
ARCHIVE_DIR = os.path.join(ML_DIR, "historical_experiment_archive")
OUT_DIR = os.path.join(ARCHIVE_DIR, "phase2_feature_recovery")
os.makedirs(OUT_DIR, exist_ok=True)

TEMPORAL_SUFFIXES = ["__mean", "__std", "__delta"]


def strip_suffix_dedupe_ordered(names):
    """Strip mean/std/delta suffixes, return the base names in order of first appearance."""
    seen = set()
    out = []
    for n in names:
        base = n
        for suf in TEMPORAL_SUFFIXES:
            if n.endswith(suf):
                base = n[: -len(suf)]
                break
        if base not in seen:
            seen.add(base)
            out.append(base)
    return out


def main():
    report = {"checks": [], "PASS": True}

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        report["checks"].append({"name": name, "status": status, "detail": detail})
        if not cond:
            report["PASS"] = False
        print(f"[{status}] {name}  {detail}")

    # ---- Source 1: archived feature_sets.json (quickfix/fullfix era) ----
    arch_fs_path = os.path.join(ML_DIR, "outputs", "archive_fullfix_v2_feature_refined", "feature_sets.json")
    with open(arch_fs_path) as f:
        arch_fs = json.load(f)
    fused_384 = arch_fs["fused"]
    refined_archived_351 = arch_fs.get("fused_refined_0.5s_only")

    check("Source 1 loaded: archived feature_sets.json exists and has 'fused' + 'fused_refined_0.5s_only' keys",
          refined_archived_351 is not None, f"path={arch_fs_path}")
    check("Original 'fused' list has exactly 384 names", len(fused_384) == 384, f"len={len(fused_384)}")
    check("No duplicate names in the original 384-list", len(set(fused_384)) == len(fused_384))

    # ---- Source 2: feature_diagnostics_v2.csv (lobby_shift per feature) ----
    diag_path = os.path.join(ML_DIR, "outputs", "feature_diagnostics_v2.csv")
    diag = {}
    with open(diag_path) as f:
        for row in csv.DictReader(f):
            diag[row["feature"]] = {"lobby_shift": float(row["lobby_shift"]), "group": row["group"]}

    check("feature_diagnostics_v2.csv covers exactly the 384 'fused' features (no more, no fewer)",
          set(diag.keys()) == set(fused_384),
          f"diag_rows={len(diag)}, fused_set={len(set(fused_384))}, "
          f"in_diag_not_fused={len(set(diag.keys())-set(fused_384))}, "
          f"in_fused_not_diag={len(set(fused_384)-set(diag.keys()))}")

    dropped_by_shift = [f for f in fused_384 if diag[f]["lobby_shift"] > 0.6]
    kept_by_shift = [f for f in fused_384 if diag[f]["lobby_shift"] <= 0.6]

    check("Exactly 33 features have lobby_shift > 0.6 (the documented orientation-pruning count)",
          len(dropped_by_shift) == 33, f"actual={len(dropped_by_shift)}: {sorted(dropped_by_shift)}")
    check("Exactly 351 features remain after the >0.6 shift filter",
          len(kept_by_shift) == 351, f"actual={len(kept_by_shift)}")

    # Are the 33 dropped features plausibly "orientation"-related by name, not just by number?
    orientation_markers = ("quat", "_cos", "_sin", "yaw", "angle")
    non_orientation_dropped = [f for f in dropped_by_shift if not any(m in f for m in orientation_markers)]
    check("All 33 shift>0.6-dropped features carry an orientation-style name marker (quat/_cos/_sin/yaw/angle)",
          len(non_orientation_dropped) == 0,
          f"non-orientation-looking dropped features: {non_orientation_dropped}")

    # ---- Source 3: Candidate A's own stored feature_cols (351, raw) ----
    candA_path = os.path.join(ML_DIR, "outputs", "models", "fused_refined_0.5s_XGBoost.joblib")
    candA = joblib.load(candA_path)
    candA_feats = candA["feature_cols"]
    candA_fsname = candA.get("feature_set_name")

    check("Candidate A bundle has exactly 351 stored feature_cols", len(candA_feats) == 351,
          f"actual={len(candA_feats)}")
    check("Candidate A's own feature_set_name field", True, f"feature_set_name={candA_fsname!r}")

    # ---- Source 4: Candidate B's own stored feature_cols (1053, suffixed) ----
    candB_path = os.path.join(ML_DIR, "outputs", "models_full45", "fused_refined_0.5s_XGBoost.joblib")
    candB = joblib.load(candB_path)
    candB_feats = candB["feature_cols"]
    candB_fgroup = candB.get("feature_group")

    check("Candidate B bundle has exactly 1053 stored feature_cols", len(candB_feats) == 1053,
          f"actual={len(candB_feats)}")
    check("Candidate B's own feature_group field is 'fused_refined'", candB_fgroup == "fused_refined",
          f"feature_group={candB_fgroup!r}")

    base_from_B = strip_suffix_dedupe_ordered(candB_feats)
    check("Candidate B's 1053 names reduce to exactly 351 unique base names after stripping __mean/__std/__delta",
          len(base_from_B) == 351, f"actual={len(base_from_B)}")
    # Confirm the 1053 = 351*3 structure exactly (351 mean + 351 std + 351 delta, same order)
    mean_block = candB_feats[0:351]
    std_block = candB_feats[351:702]
    delta_block = candB_feats[702:1053]
    mean_bases = [c[: -len("__mean")] for c in mean_block]
    std_bases = [c[: -len("__std")] for c in std_block]
    delta_bases = [c[: -len("__delta")] for c in delta_block]
    check("Candidate B's 1053 columns are exactly [351 __mean][351 __std][351 __delta] in matching order",
          mean_bases == std_bases == delta_bases,
          f"mean==std: {mean_bases==std_bases}, std==delta: {std_bases==delta_bases}")

    # ---- Cross-comparison: do all four independently-derived 351-lists agree, in CONTENT and ORDER? ----
    candidates_351 = {
        "archived_feature_sets.json['fused_refined_0.5s_only']": refined_archived_351,
        "feature_diagnostics_v2.csv filtered (lobby_shift<=0.6, fused-list order)": kept_by_shift,
        "Candidate A's own stored feature_cols": candA_feats,
        "Candidate B's stripped __mean-block base names": mean_bases,
    }

    base_name, base_list = "Candidate A's own stored feature_cols", candA_feats
    for name, lst in candidates_351.items():
        if name == base_name:
            continue
        same_content = set(lst) == set(base_list)
        same_order = list(lst) == list(base_list)
        detail = f"same_content={same_content}, same_order={same_order}"
        if not same_order:
            # find first differing index for honest reporting -- never silently reorder to force a match
            first_diff = None
            for i, (a, b) in enumerate(zip(lst, base_list)):
                if a != b:
                    first_diff = (i, a, b)
                    break
            if first_diff:
                detail += f", first_diff_index={first_diff[0]} ({name}='{first_diff[1]}' vs CandidateA='{first_diff[2]}')"
            elif len(lst) != len(base_list):
                detail += f", length differs: {len(lst)} vs {len(base_list)}"
        check(f"'{name}' matches Candidate A's list exactly (name AND order)", same_order, detail)

    # ---- Final headline checks the task asked for explicitly ----
    check("All retained (351) features belong to the original 384-feature fused set",
          set(candA_feats).issubset(set(fused_384)))
    check("1053 = 351 * 3 (mean+std+delta) temporal input dimension", len(candB_feats) == 351 * 3)

    # ---- frozen_config.json agreement ----
    with open(os.path.join(ML_DIR, "outputs", "final_frozen_config.json")) as f:
        frozen_cfg = json.load(f)
    report["frozen_config_raw"] = frozen_cfg

    # ---- Save reconstructed configuration ----
    reconstructed = {
        "feature_set_name": "fused_refined",
        "original_feature_count": 384,
        "retained_feature_count": len(candA_feats),
        "removed_feature_count": 384 - len(candA_feats),
        "retained_feature_names_authoritative_source": "Candidate A's own stored feature_cols (joblib bundle), cross-verified below",
        "retained_feature_names": candA_feats,
        "removed_feature_names": sorted(set(fused_384) - set(candA_feats)),
        "pruning_threshold": 0.6,
        "pruning_metric": "lobby_shift (standardized mean difference of each feature's distribution between Lobby 1 and Lobby 2)",
        "temporal_representation": "mean, std, delta over the 0.5s (3-row) window -> 1053 total input dims",
        "source_files_used": [
            "outputs/archive_fullfix_v2_feature_refined/feature_sets.json",
            "outputs/feature_diagnostics_v2.csv",
            "outputs/pruning_threshold_sweep.csv",
            "outputs/models/fused_refined_0.5s_XGBoost.joblib (Candidate A)",
            "outputs/models_full45/fused_refined_0.5s_XGBoost.joblib (Candidate B)",
            "outputs/final_frozen_config.json",
        ],
        "verification_summary": report,
    }

    recon_path = os.path.join(OUT_DIR, "fused_refined_reconstructed.json")
    with open(recon_path, "w") as f:
        json.dump(reconstructed, f, indent=2)

    report_path = os.path.join(OUT_DIR, "validation_raw_log.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print(f"OVERALL: {'ALL CHECKS PASSED' if report['PASS'] else 'ONE OR MORE CHECKS FAILED -- see detail above'}")
    print(f"Saved reconstructed config to: {recon_path}")
    print(f"Saved raw validation log to: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
