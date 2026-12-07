"""
Grouping of the 351 base feature names into families.

IMPORTANT — scope of what this module claims
--------------------------------------------
Every rule below is derived from naming conventions that are *documented in
the project's own source code*, principally ``features.py`` (which defines the
skeleton / relative split, the ``REL_KEYWORDS`` list, the quaternion and
``_cos``/``_sin`` encodings, and the absolute-pose columns that were dropped).

This module performs **naming-convention grouping only**.  It does not assign
behavioural meaning to individual features and it makes no causal claim: a
feature appearing with high importance means the gradient-boosted trees used
it to split, not that it causes interaction.
"""

from __future__ import annotations

FAMILY_ORDER = [
    "Robot/cart-relative geometry",
    "Joint orientation (quaternion)",
    "Joint orientation (cyclical cos/sin)",
    "Body motion and speed",
    "Interaction-state and button channels",
    "Other",
]

FAMILY_NOTES = {
    "Robot/cart-relative geometry": (
        "Distances and angles between the person (or a specific joint) and the "
        "robot or its cart. Selected by the `REL_KEYWORDS` rule in features.py "
        "(`robot`, `dist`, `facing`, `to_cart`, `to_robot`, "
        "`within_min_distance`, `looking_at_robot`). Absolute robot and cart "
        "pose columns were deliberately removed from this family because they "
        "encode a fixed per-lobby location fingerprint."
    ),
    "Joint orientation (quaternion)": (
        "Quaternion components (`_quat_w/x/y/z`) of skeleton joints. Retained "
        "by features.py because orientation is camera-origin-invariant, unlike "
        "raw joint x/y/z coordinates, which were dropped in `fullfix` mode."
    ),
    "Joint orientation (cyclical cos/sin)": (
        "Sine/cosine encodings of joint angles. A cyclical encoding avoids the "
        "wrap-around discontinuity at 0/2π that a raw angle would introduce."
    ),
    "Body motion and speed": (
        "Velocity and movement-state channels such as `x_vel`, `y_vel`, "
        "`person_velocity` and the walking-speed indicators."
    ),
    "Interaction-state and button channels": (
        "Dataset channels recording the physical button panel and related "
        "state flags that are present in the retained feature list."
    ),
    "Other": (
        "Retained columns that do not match any of the naming rules above. "
        "They are listed without interpretation."
    ),
}

_REL_KEYWORDS = (
    "robot", "dist", "facing", "to_cart", "to_robot",
    "within_min_distance", "looking_at_robot",
)
_MOTION_TOKENS = ("vel", "velocity", "speed", "walking", "moving", "stationary")
_STATE_TOKENS = ("button", "engaged", "interact")


def feature_family(name: str) -> str:
    """Assign one base feature name to a family using documented conventions."""
    low = name.lower()
    if any(tok in low for tok in _STATE_TOKENS):
        return "Interaction-state and button channels"
    if any(k in low for k in _REL_KEYWORDS):
        return "Robot/cart-relative geometry"
    if any(tok in low for tok in _MOTION_TOKENS):
        return "Body motion and speed"
    if "quat" in low:
        return "Joint orientation (quaternion)"
    if low.endswith("_cos") or low.endswith("_sin"):
        return "Joint orientation (cyclical cos/sin)"
    return "Other"


def base_name(column: str) -> str:
    """Strip a `__mean` / `__std` / `__delta` suffix from a model column name."""
    for suffix in ("__mean", "__std", "__delta"):
        if column.endswith(suffix):
            return column[: -len(suffix)]
    return column


def temporal_part(column: str) -> str:
    for suffix in ("__mean", "__std", "__delta"):
        if column.endswith(suffix):
            return suffix.lstrip("_")
    return ""


def family_counts(base_features) -> dict[str, int]:
    counts = {fam: 0 for fam in FAMILY_ORDER}
    for name in base_features:
        counts[feature_family(name)] += 1
    return {k: v for k, v in counts.items() if v}
