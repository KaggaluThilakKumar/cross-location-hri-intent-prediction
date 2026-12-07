"""
Plain-language explanations of the technical terms used in the demonstration.

The terminology itself is never removed — a faculty member from another field
should be able to follow the application without the project becoming vague.
Each entry is one sentence a non-specialist can read, written so it is still
accurate to a specialist.

Used three ways in ``app.py``: as Streamlit ``help=`` tooltips on controls and
metrics, as short captions beside charts, and as one glossary expander.
"""

from __future__ import annotations

GLOSSARY: dict[str, str] = {
    # ---- what the model observes --------------------------------------
    "Skeleton features":
        "Information about a person's body-joint positions and movement — how "
        "they are turned, how steadily they are walking, whether their posture "
        "is changing.",
    "Relative-position features":
        "Information describing the person's position and orientation relative "
        "to the robot — how far away they are, whether they are facing it, "
        "whether the gap is closing.",
    "Fused features":
        "A combination of skeleton and relative-position information. "
        "`fused_refined` is the fused set after location-dependent features "
        "were pruned.",
    "Observation window":
        "The short slice of time the model looks at before deciding — 0.5 "
        "seconds here, which is three frames at the dataset's 5 Hz sampling "
        "rate.",
    "mean / std / delta":
        "Three ways of summarising a signal over the observation window: its "
        "average level (mean), how much it varied (standard deviation), and "
        "how much it changed from start to end (delta).",

    # ---- the model ------------------------------------------------------
    "XGBoost":
        "The machine-learning algorithm used to classify the observations. It "
        "builds many small decision trees in sequence, each correcting the "
        "errors of the ones before it.",
    "scale_pos_weight":
        "A setting that tells the algorithm to take the rare 'interaction' "
        "cases more seriously, in proportion to how rare they are.",
    "Classification probability threshold":
        "The cut-off applied to the model's output probability. At 0.4, any "
        "observation scored 0.4 or above is predicted as 'will interact'.",
    "Feature-pruning threshold":
        "A completely separate parameter, 0.6, used during feature "
        "engineering to decide which features to keep. It has nothing to do "
        "with the 0.4 decision cut-off.",

    # ---- how it is judged -------------------------------------------------
    "Precision":
        "Of the people the model flagged as about to interact, the fraction "
        "who really did.",
    "Recall":
        "Of the people who really did interact, the fraction the model caught.",
    "F1-score":
        "A measure that balances precision and recall into one number. It is "
        "low unless both are reasonable.",
    "PR-AUC":
        "Area under the precision-recall curve — a summary of ranking quality "
        "that stays meaningful when one class is very rare.",
    "ROC-AUC":
        "The chance that a randomly chosen person who did interact is ranked "
        "above a randomly chosen person who did not.",
    "Class imbalance":
        "When one outcome is far more common than the other. Here only about "
        "4.8 % of observations are interactions, which is why accuracy is "
        "never reported.",

    # ---- outcomes -----------------------------------------------------------
    "True Positive (TP)":
        "An interaction happened, and the model predicted it. A correct catch.",
    "True Negative (TN)":
        "No interaction happened, and the model predicted none. A correct pass.",
    "False Positive (FP)":
        "The model predicted an interaction, but none happened. A false alarm.",
    "False Negative (FN)":
        "An actual interaction that the model predicted as no interaction. A "
        "missed detection.",
    "Confusion matrix":
        "A two-by-two table counting those four outcomes across every "
        "observation.",

    # ---- study design ---------------------------------------------------------
    "Cross-location evaluation":
        "Training in one physical place and testing in a different one, to see "
        "how much performance survives the move.",
    "Held-out":
        "Data set aside and never used for training or tuning, so it gives an "
        "honest measure of performance.",
    "Frozen model":
        "A model whose settings were fixed and recorded before the held-out "
        "data was ever scored, so the result cannot be tuned after the fact.",
    "future_interaction":
        "The dataset's own label marking that an interaction follows shortly. "
        "It is an observable annotation used as a proxy — not a measurement of "
        "what a person was thinking.",
    "lobby_shift":
        "A number measuring how differently a feature behaves between the two "
        "lobbies. It was used to prune features that describe the room rather "
        "than the person.",
}


def tip(term: str) -> str:
    """The plain-language explanation, for a Streamlit ``help=`` argument."""
    return GLOSSARY.get(term, "")


def describe(term: str) -> str:
    """'Term — explanation', for inline captions."""
    text = GLOSSARY.get(term)
    return f"**{term}** — {text}" if text else f"**{term}**"


GROUPS: dict[str, list[str]] = {
    "What the model observes": [
        "Skeleton features", "Relative-position features", "Fused features",
        "Observation window", "mean / std / delta",
    ],
    "The model": [
        "XGBoost", "scale_pos_weight", "Classification probability threshold",
        "Feature-pruning threshold",
    ],
    "How it is judged": [
        "Precision", "Recall", "F1-score", "PR-AUC", "ROC-AUC",
        "Class imbalance",
    ],
    "Prediction outcomes": [
        "True Positive (TP)", "True Negative (TN)", "False Positive (FP)",
        "False Negative (FN)", "Confusion matrix",
    ],
    "Study design": [
        "Cross-location evaluation", "Held-out", "Frozen model",
        "future_interaction", "lobby_shift",
    ],
}
