"""
2. features.py
Stage 2 of PAR-D Intent Prediction Pipeline.

Builds feature sets from outputs/cleaned_data.parquet, with a MODE switch:

  MODE = "quickfix"  -> drop absolute robot/cart pose columns only
                        (the original bug: REL_KEYWORDS' "robot" keyword pulled
                        raw absolute robot/cart position+orientation into the
                        "relative" feature set, contaminating relative & fused)
  MODE = "fullfix"   -> quickfix, PLUS drop raw absolute skeleton joint x/y/z
                        coordinates (they're in each lobby's own Kinect camera
                        frame and are not comparable across lobbies either).
                        Keeps joint quaternions and joint _cos/_sin encodings,
                        which are orientation-only and camera-origin-invariant.

Set MODE via the FEATURESET_MODE environment variable ("quickfix" or "fullfix").
Saves outputs/feature_sets.json (used by train.py / evaluate.py) and also a
mode-tagged copy outputs/feature_sets_<mode>.json for the record.
"""

import os
import json
import pandas as pd

CLEAN_DATA_PATH = os.path.join("outputs", "cleaned_data.parquet")
OUTPUT_DIR = "outputs"

MODE = os.environ.get("FEATURESET_MODE", "fullfix")
assert MODE in ("quickfix", "fullfix"), f"Unknown FEATURESET_MODE: {MODE}"

METADATA_AND_TARGET_COLS = [
    "seq_id", "pid", "original_file_name", "original_frame_id", "pkl_file",
    "resampled_timestamp", "skel_timestamp", "shutter_timestamp", "tf_timestamp", "timestamp", "feng_time",
    "future_interaction", "future_interaction_4_sec", "currently_interacting", "interacting",
    "interacting_delayed", "has_interacted", "will_interact", "engaged_smoothed", "button_pressed", "is_button_presser",
    "shutter_action", "shutter_action_greeting", "shutter_action_greeting_follow", "shutter_action_greeting_gaze_only",
    "shutter_action_greeting_ignore", "shutter_action_missing", "shutter_action_waiting", "source_lobby"
]

REL_KEYWORDS = ["robot", "dist", "facing", "to_cart", "to_robot", "within_min_distance", "looking_at_robot"]

# Absolute robot/cart pose columns — these are the robot's own fixed position and
# orientation in each lobby's coordinate system (a location fingerprint), NOT a
# relative-to-person quantity. Dropped entirely in both quickfix and fullfix.
ABS_ROBOT_CART_POSE_PATTERNS = [
    "robot_base_x", "robot_base_y", "robot_base_z", "robot_base_yaw",
    "robot_base_quat_w", "robot_base_quat_x", "robot_base_quat_y", "robot_base_quat_z",
    "robot_head_x", "robot_head_y", "robot_head_z", "robot_head_yaw",
    "robot_head_quat_w", "robot_head_quat_x", "robot_head_quat_y", "robot_head_quat_z",
    "cart_x", "cart_y", "cart_z", "cart_yaw",
    "cart_quat_w", "cart_quat_x", "cart_quat_y", "cart_quat_z",
    # cos/sin-encoded versions of the SAME absolute robot/cart position — these are not
    # relative angles, they are a cyclical encoding of the robot's own fixed x/y/z position
    # in each lobby's coordinate frame, discovered via a lobby-distribution-shift check
    # (standardized mean difference of 10-20+ vs <1 for genuine features).
    "robot_base_x_cos", "robot_base_x_sin", "robot_base_y_cos", "robot_base_y_sin",
    "robot_base_z_cos", "robot_base_z_sin",
    "robot_head_x_cos", "robot_head_x_sin", "robot_head_y_cos", "robot_head_y_sin",
    "robot_head_z_cos", "robot_head_z_sin",
    "cart_x_cos", "cart_x_sin", "cart_y_cos", "cart_y_sin", "cart_z_cos", "cart_z_sin",
]

def is_abs_robot_cart_pose(col):
    # exact match only (avoid accidentally matching e.g. "robot_base_to_head_dist_x" style names)
    return col in ABS_ROBOT_CART_POSE_PATTERNS

def is_raw_skeleton_xyz(col):
    """
    True for a raw absolute joint coordinate: ends in _x/_y/_z, is not a _cos/_sin
    encoding, is not a quaternion component, and is not one of the robot/cart pose
    columns (handled separately) or non-joint scalar columns like x_vel/y_vel.
    """
    if col.endswith("_cos") or col.endswith("_sin"):
        return False
    if "quat" in col:
        return False
    if col in ("x_vel", "y_vel", "person_velocity"):
        return False
    if is_abs_robot_cart_pose(col):
        return False
    if col in ("angle_from_head_to_cart", "angle_from_pelvis_to_cart", "angle_from_spine_chest_to_cart"):
        return False
    return col.endswith("_x") or col.endswith("_y") or col.endswith("_z")

def build_feature_sets(clean_data_path=CLEAN_DATA_PATH, output_dir=OUTPUT_DIR, mode=MODE):
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(clean_data_path):
        raise FileNotFoundError(f"Cleaned dataset not found at {clean_data_path}. Run load_data.py first.")

    df = pd.read_parquet(clean_data_path)
    all_cols = list(df.columns)

    feature_cols = [c for c in all_cols if c not in METADATA_AND_TARGET_COLS]

    # Step 1: original bucketing (as before the fix)
    relative_cols_raw = [c for c in feature_cols if any(k in c for k in REL_KEYWORDS)]
    skeleton_cols_raw = [c for c in feature_cols if c not in relative_cols_raw]

    # Step 2: drop absolute robot/cart pose from BOTH buckets (quickfix + fullfix)
    abs_pose_found = [c for c in feature_cols if is_abs_robot_cart_pose(c)]
    relative_cols = [c for c in relative_cols_raw if c not in abs_pose_found]
    skeleton_cols = [c for c in skeleton_cols_raw if c not in abs_pose_found]

    dropped_raw_skel_xyz = []
    if mode == "fullfix":
        # Step 3: also drop raw absolute skeleton joint x/y/z coordinates
        dropped_raw_skel_xyz = [c for c in skeleton_cols if is_raw_skeleton_xyz(c)]
        skeleton_cols = [c for c in skeleton_cols if c not in dropped_raw_skel_xyz]
        # these were never in "relative" to begin with, so relative_cols is unaffected

    fused_cols = list(skeleton_cols) + list(relative_cols)

    feature_sets = {
        "skeleton": skeleton_cols,
        "relative": relative_cols,
        "fused": fused_cols
    }

    out_path = os.path.join(output_dir, "feature_sets.json")
    with open(out_path, "w") as f:
        json.dump(feature_sets, f, indent=2)
    tagged_path = os.path.join(output_dir, f"feature_sets_{mode}.json")
    with open(tagged_path, "w") as f:
        json.dump(feature_sets, f, indent=2)

    print("\n" + "="*70)
    print(f"[features] FEATURE SETS BUILT — MODE = {mode}")
    print(f"Total raw feature columns available: {len(feature_cols)}")
    print(f"Absolute robot/cart pose columns dropped ({len(abs_pose_found)}): {sorted(abs_pose_found)}")
    if mode == "fullfix":
        print(f"Raw absolute skeleton x/y/z columns dropped ({len(dropped_raw_skel_xyz)}): {sorted(dropped_raw_skel_xyz)}")
    print(f"  a) Skeleton-only columns: {len(skeleton_cols)}  (was {len(skeleton_cols_raw)} before pose fix)")
    print(f"  b) Relative-position-only columns: {len(relative_cols)}  (was {len(relative_cols_raw)} before pose fix)")
    print(f"  c) Fused columns: {len(fused_cols)}")
    print(f"Saved feature set mapping to: {out_path}")
    print(f"Saved mode-tagged copy to: {tagged_path}")
    print("="*70 + "\n")

    return feature_sets

if __name__ == "__main__":
    build_feature_sets()
