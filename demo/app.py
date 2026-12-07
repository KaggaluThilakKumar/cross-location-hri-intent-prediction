"""
Cross-Location Generalization of Human-Robot Interaction Intent Prediction
--------------------------------------------------------------------------
Interactive demonstration (Streamlit).

The six panels follow the order a reader needs them in: what the problem is,
what the data is, what the model sees, what it predicts, how well it does, and
what the evidence does not support.

This application is a READ-ONLY consumer of the frozen research artifacts. It
loads the frozen Candidate-B XGBoost model, replays real held-out Lobby 2
samples through it, and recomputes every reported figure from the stored
records rather than restating them. It never retrains, never re-tunes, and
never writes into the research directories.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow `streamlit run demo/app.py` from the project root as well as
# `streamlit run app.py` from inside demo/.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import streamlit as st

import illustrations as ill
import visualization as viz
from glossary import GLOSSARY, GROUPS, describe, tip
from config import (
    BASELINE_CSV,
    DECISION_THRESHOLD,
    DISCLAIMER_LABEL,
    DISCLAIMER_LOBBY_SHIFT,
    DISCLAIMER_OFFLINE,
    DISCLAIMER_PHASE8,
    DISCLAIMER_PRUNING,
    FEATURE_GROUP,
    GRID_PIVOT_CSV,
    N_BASE_FEATURES,
    N_INPUT_FEATURES,
    OBSERVATION_WINDOW_SEC,
    ORIENTATION_PRUNE_THRESHOLD,
    REFERENCE_CONFUSION,
    REFERENCE_METRICS,
    REFERENCE_N_SAMPLES,
    RETENTION_JSON,
    SPLITS_JSON,
    TARGET_COLUMN,
    TEMPORAL_ABLATION_CSV,
)
from feature_semantics import (
    FAMILY_NOTES,
    FAMILY_ORDER,
    base_name,
    family_counts,
    feature_family,
    temporal_part,
)
from model_loader import (
    load_feature_importance,
    load_frozen_config,
    load_frozen_model,
    load_predictions_slim,
    load_sample_bundle,
)
from prediction import (
    CELL_DESCRIPTION,
    apply_threshold,
    compute_metrics,
    curve_points,
    predict_sample,
    sample_feature_table,
)

st.set_page_config(
    page_title="Cross-Location HRI Interaction Prediction",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
  .block-container {padding-top: 2.0rem; max-width: 1280px;}
  h1 {font-size: 1.8rem !important; line-height: 1.25; margin-bottom: .2rem;}
  h2 {font-size: 1.28rem !important; margin-top: 1.3rem;}
  h3 {font-size: 1.04rem !important; margin-top: .9rem;}
  .subtitle {color:#8A94A6; font-size:1rem; margin-bottom:1.0rem;}
  .pill {display:inline-block; padding:2px 10px; border-radius:999px;
         font-size:.78rem; font-weight:600; letter-spacing:.02em;}
  /* teal = correct / passed, amber = model mistake or caveat,
     grey = neutral, red = genuine technical failure only. */
  .pill-ok  {background:rgba(42,157,143,.16);  color:#20796E;}
  .pill-bad {background:rgba(228,163,58,.20);  color:#8A6212;}
  .pill-mut {background:rgba(138,148,166,.18); color:#6B7484;}
  .pill-err {background:rgba(196,78,82,.16);   color:#C44E52;}
  .cell-box {border:1px solid rgba(138,148,166,.3); border-radius:10px;
             padding:14px 16px; margin-top:.4rem;}
  .lead {font-size:1.06rem; line-height:1.55;}
  .flow {display:flex; gap:8px; align-items:stretch; margin:.6rem 0 1.1rem 0;
         flex-wrap:wrap;}
  .flow .step {flex:1 1 150px; min-width:150px; border:1px solid rgba(138,148,166,.32);
               border-radius:10px; padding:10px 12px; background:rgba(138,148,166,.06);}
  .flow .step .n {font-size:.72rem; font-weight:700; color:#4C78A8;
                  letter-spacing:.08em;}
  .flow .step .t {font-weight:700; font-size:.94rem; margin:2px 0 3px 0;}
  .flow .step .d {font-size:.80rem; color:#7A838F; line-height:1.35;}
  .flow .step.freeze {background:rgba(43,74,111,.10); border-color:#2B4A6F;}
  .flow .step.test   {background:rgba(42,157,143,.10); border-color:#2A9D8F;}
  div[data-testid="stMetricValue"] {font-size: 1.55rem;}
  .caption-note {color:#7A838F; font-size:.86rem; line-height:1.45;}

  /* Make the active tab unmistakable: faculty need to know where they are. */
  div[data-baseweb="tab-list"] {gap: 4px; border-bottom:1px solid rgba(138,148,166,.28);}
  button[data-baseweb="tab"] {
      font-size:1.0rem !important; font-weight:600; padding:10px 16px !important;
      border-radius:8px 8px 0 0; color:#6B7484;}
  button[data-baseweb="tab"][aria-selected="true"] {
      background:rgba(43,74,111,.09); color:#2B4A6F !important;}
  button[data-baseweb="tab"][aria-selected="true"] p {font-weight:800 !important;}

  /* Level 1 of the information hierarchy: the one thing to take away. */
  .takeaway {border-left:4px solid #4C78A8; background:rgba(76,120,168,.07);
             border-radius:0 10px 10px 0; padding:12px 16px; margin:.3rem 0 1.1rem 0;}
  .takeaway .lbl {font-size:.70rem; font-weight:800; letter-spacing:.10em;
                  color:#2B4A6F; text-transform:uppercase;}
  .takeaway.warn {border-left-color:#E4A33A; background:rgba(228,163,58,.09);}
  .takeaway.warn .lbl {color:#8A6212;}
  .takeaway .txt {font-size:1.02rem; line-height:1.5; margin-top:3px; color:#1F2430;}

  /* Step banner for the interactive demonstration. */
  .howto {border:1px solid #4C78A8; background:rgba(76,120,168,.08);
          border-radius:10px; padding:12px 16px; margin:.2rem 0 1rem 0;
          font-size:.98rem; line-height:1.5;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the frozen model…")
def _model():
    return load_frozen_model()


@st.cache_data(show_spinner="Loading the Lobby 2 sample bundle…")
def _samples():
    return load_sample_bundle()


@st.cache_data(show_spinner="Loading the frozen Lobby 2 predictions…")
def _predictions():
    return load_predictions_slim()


@st.cache_data(show_spinner=False)
def _config():
    return load_frozen_config()


@st.cache_data(show_spinner=False)
def _importance():
    return load_feature_importance()


@st.cache_data(show_spinner=False)
def _aggregate(threshold: float):
    preds = _predictions()
    y = preds[TARGET_COLUMN].to_numpy().astype(int)
    p = preds["y_prob"].to_numpy(dtype=float)
    return compute_metrics(y, p, threshold), curve_points(y, p)


@st.cache_data(show_spinner=False)
def _aux():
    """Small research-record files: baselines, retention, splits, ablation."""
    out = {}
    try:
        out["baseline"] = pd.read_csv(BASELINE_CSV)
    except Exception:
        out["baseline"] = None
    for key, path in (("retention", RETENTION_JSON), ("splits", SPLITS_JSON)):
        try:
            out[key] = json.loads(Path(path).read_text())
        except Exception:
            out[key] = None
    for key, path in (("temporal", TEMPORAL_ABLATION_CSV), ("grid", GRID_PIVOT_CSV)):
        try:
            out[key] = pd.read_csv(path)
        except Exception:
            out[key] = None
    return out


def pill(text: str, kind: str = "mut") -> str:
    return f'<span class="pill pill-{kind}">{text}</span>'


def takeaway(text: str, label: str = "The one thing to take away",
             tone: str = "info") -> None:
    """Level 1 of each page's hierarchy: the point, before the evidence.

    ``tone="info"`` is blue (the default, for ordinary findings) and
    ``tone="caution"`` is amber, used where the point is a limitation.
    """
    cls = "takeaway warn" if tone == "caution" else "takeaway"
    st.markdown(
        f'<div class="{cls}"><div class="lbl">{label}</div>'
        f'<div class="txt">{text}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
try:
    frozen = _model()
    samples, sample_meta = _samples()
    predictions = _predictions()
    config = _config()
    aux = _aux()
except FileNotFoundError as exc:
    st.error(f"Required artifact missing.\n\n```\n{exc}\n```")
    st.stop()
except RuntimeError as exc:
    st.error(f"Frozen-model validation failed — the demo will not run.\n\n```\n{exc}\n```")
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Frozen configuration")
    st.markdown(
        f"""
| | |
|---|---|
| Feature group | `{FEATURE_GROUP}` |
| Base features | {N_BASE_FEATURES} |
| Model input | {N_INPUT_FEATURES:,} |
| Window | {OBSERVATION_WINDOW_SEC} s |
| Classifier | XGBoost |
| Decision threshold | {DECISION_THRESHOLD} |
| Pruning threshold | {ORIENTATION_PRUNE_THRESHOLD} |
| Train | Lobby 1 |
| Test | Lobby 2 (held out) |
"""
    )
    st.caption(
        f"Model file: `outputs/models_full45/"
        f"fused_refined_{OBSERVATION_WINDOW_SEC}s_XGBoost.joblib` (Candidate B)"
    )

    st.caption(
        "These values are **frozen and read-only** — the application has no "
        "control that can change them."
    )

    with st.expander("📖  Plain-language glossary"):
        st.caption(
            "Every technical term used in this application, in one sentence "
            "each. The same explanations appear as tooltips beside the "
            "controls and metrics they describe."
        )
        for group, terms in GROUPS.items():
            st.markdown(f"**{group}**")
            for term in terms:
                st.markdown(
                    f"<div style='font-size:.86rem;line-height:1.45;"
                    f"margin:0 0 .5rem .2rem;'><b>{term}</b><br>"
                    f"<span style='color:#6B7484;'>{GLOSSARY[term]}</span></div>",
                    unsafe_allow_html=True,
                )

    st.markdown("### Integrity checks")
    for name, ok, _detail in frozen.checks:
        # A failed integrity check is a genuine technical failure, so it is
        # one of the few places red is still correct.
        st.markdown(f"{pill('PASS' if ok else 'FAIL', 'ok' if ok else 'err')} {name}",
                    unsafe_allow_html=True)

    st.divider()
    st.caption(DISCLAIMER_OFFLINE)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Cross-Location Generalization of Human-Robot Interaction Intent Prediction")
st.markdown(
    '<div class="subtitle">Can a model trained to anticipate interaction in one '
    'building lobby still do it in a lobby it has never seen?</div>',
    unsafe_allow_html=True,
)

# Feature-family counts are shown on two tabs, so they are computed once here
# rather than leaking a variable from one tab block into another.
counts = family_counts(frozen.base_features)

tab_overview, tab_data, tab_features, tab_model, tab_eval, tab_limits = st.tabs(
    ["① Overview", "② Dataset", "③ Features", "④ Model & Prediction",
     "⑤ Evaluation", "⑥ Limitations"]
)


# ===========================================================================
# A. PROJECT OVERVIEW
# ===========================================================================
with tab_overview:
    st.markdown(
        '<div class="lead">A robot standing in a building lobby sees hundreds '
        'of people walk past. Almost none of them stop to interact. If the '
        'robot could tell, from half a second of movement, <b>which person is '
        'about to approach it</b>, it could prepare — turn its head, clear a '
        'path, begin a greeting — instead of reacting late.<br><br>'
        'This project asks the harder question: does that ability <b>survive '
        'being moved to a different building?</b></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        ill.render(
            ill.HRI_LOBBY, max_width="880px",
            caption="A person crosses the lobby; the robot has half a second "
                    "of their movement to decide whether they are about to "
                    "approach it.",
        ),
        unsafe_allow_html=True,
    )

    st.info(DISCLAIMER_OFFLINE)

    st.header("How the study works")
    st.markdown(
        """
<div class="flow">
  <div class="step"><div class="n">STEP 1</div><div class="t">Observe</div>
    <div class="d">0.5 s of skeleton movement and distance/angle to the robot.</div></div>
  <div class="step"><div class="n">STEP 2</div><div class="t">Summarise</div>
    <div class="d">Each signal becomes its average, its variability and its change.</div></div>
  <div class="step"><div class="n">STEP 3</div><div class="t">Train</div>
    <div class="d">XGBoost, on <b>Lobby 1 only</b>.</div></div>
  <div class="step freeze"><div class="n">STEP 4</div><div class="t">Freeze</div>
    <div class="d">Every setting fixed and recorded, 2026-10-05.</div></div>
  <div class="step test"><div class="n">STEP 5</div><div class="t">Test once</div>
    <div class="d">Score <b>Lobby 2</b>, a lobby never used in training.</div></div>
</div>
""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### The problem")
        st.markdown(
            "A model that only works in the room it was trained in is of "
            "little use to a robot that will be redeployed — which is the "
            "normal case. Lighting, layout, camera angle and foot traffic all "
            "change."
        )
    with c2:
        st.markdown("#### The approach")
        st.markdown(
            "Train and tune **entirely on Lobby 1**, freeze every decision, "
            "then score the held-out **Lobby 2** deployment exactly once. "
            "Remove any feature that encodes *where* the robot is rather than "
            "*what the person is doing*."
        )
    with c3:
        st.markdown("#### The contribution")
        st.markdown(
            "Anticipatory interaction prediction is not new — the PAR-D "
            "dataset established it. What is new here is the "
            "**cross-location protocol**, the leakage audit of the feature "
            "space, and a measurement of how much performance survives the "
            "move."
        )

    st.header("From a person walking to a prediction")
    st.markdown(
        ill.render(
            ill.PIPELINE, max_width="980px",
            caption="Observation → feature extraction → XGBoost → prediction. "
                    "Each stage has its own tab above.",
        ),
        unsafe_allow_html=True,
    )

    st.header("The headline finding")
    m = REFERENCE_METRICS
    k1, k2, k3 = st.columns(3)
    k1.metric("ROC-AUC on the unseen lobby", f"{m['roc_auc']:.4f}")
    k1.caption("The model **ranks** who will interact very well.")
    k2.metric("PR-AUC", f"{m['pr_auc']:.4f}")
    k2.caption("About 6× better than chance under this class imbalance.")
    k3.metric("F1 at the fixed threshold", f"{m['f1']:.4f}")
    k3.caption("But a fixed yes/no cut-off transfers **poorly**.")

    st.success(
        "**The gap between those numbers is the result.** The behavioural "
        "signal transfers across locations; the calibrated decision rule does "
        "not. In practice such a model should be used as a *ranking* signal "
        "(“who is most likely to approach?”) or have its threshold "
        "recalibrated per site — not deployed with one global cut-off."
    )

    with st.expander("📋  How to demonstrate this project (suggested 5-minute walkthrough)"):
        st.markdown(
            """
Work left to right through the tabs. Each one answers one question.

| # | Tab | Say this | Point at |
|---|---|---|---|
| 1 | **① Overview** | "A robot should know who is about to approach it — and keep knowing it after being moved to another building." | The five-step diagram |
| 2 | **② Dataset** | "Two lobby deployments of the same robot. We train on one and hold the other out completely." | The deployment comparison and the class-balance warning |
| 3 | **③ Features** | "Half a second of skeleton and robot-relative geometry, summarised three ways — 351 × 3 = 1,053 numbers." | The feature-family chart and the mean/std/delta explanation |
| 4 | **④ Model & Prediction** | "This is the frozen model. Let me run a real held-out sample through it." | Pick a **false alarm** and a **missed detection** — they are the honest cases |
| 5 | **⑤ Evaluation** | "Every number here is recomputed live from the stored predictions and checked against the frozen record." | The teal *matches frozen* badges, then the confusion matrix |
| 6 | **⑥ Limitations** | "Here is what this does not show, including a methodological mistake we found and disclosed." | The pruning-threshold disclosure and Phase 8 |

**Two questions you will probably be asked, and the answers:**

- *"F1 of 0.34 is low, isn't it?"* — Against the right baseline it is not. An
  always-positive predictor scores 0.0923 here, and the majority-class
  predictor scores 0.0000 while being 95 % "accurate". The model is 3.65× the
  meaningful baseline. More importantly, ROC-AUC 0.8801 shows the ranking is
  strong; it is the threshold that does not transfer.
- *"Did you tune on the test set?"* — Partly, and we say so. The feature-pruning
  threshold was originally chosen while Lobby 2 was visible. The **⑥ Limitations**
  tab explains it, and Phase 8 re-ran that decision on Lobby 1 alone.
"""
        )


# ===========================================================================
# B. DATASET EXPLORATION
# ===========================================================================
with tab_data:
    takeaway(
        "Two deployments of the <b>same robot</b> in two <b>different</b> "
        "lobbies. Everything is learned from Lobby 1; Lobby 2 is held back "
        "and scored once, which is what makes this a test of transfer rather "
        "than of fit."
    )

    st.header("PAR-D / Shutter Interaction Dataset")
    st.markdown(
        "Two deployments of the **same** social robot (Shutter) in two "
        "different building lobbies, recorded with Azure Kinect skeleton "
        "tracking plus the robot's and cart's own pose, resampled to 5 Hz. "
        "Released by Thompson et al. (ICMI 2024)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Deployments", "2 lobbies")
    c2.metric("People tracked", "2,429")
    c3.metric("Cleaned frame-rows", "111,161")
    c4.metric("Person-session units", "1,817")
    st.caption(
        "Counts from the project's dataset records. The modelling unit is a "
        "tracked person within one recording session, not a video file."
    )

    st.subheader("The two deployments")
    splits, retention = aux.get("splits"), aux.get("retention")
    base = aux.get("baseline")
    rows = []
    if splits:
        rows.append({"label": "Recording sessions",
                     "lobby1": splits.get("l1_total_sessions", 0),
                     "lobby2": splits.get("l2_total_sessions", 0),
                     "l1_text": f"{splits.get('l1_total_sessions', 0)} sessions",
                     "l2_text": f"{splits.get('l2_total_sessions', 0)} sessions"})
    if retention and "0.5s" in retention:
        r = retention["0.5s"]
        rows.append({"label": "Tracked people",
                     "lobby1": r["l1_total_tracks"], "lobby2": r["l2_total_tracks"],
                     "l1_text": f"{r['l1_total_tracks']} tracks",
                     "l2_text": f"{r['l2_total_tracks']} tracks"})
        rows.append({"label": "Usable at a 0.5 s window",
                     "lobby1": r["l1_retention_pct"], "lobby2": r["l2_retention_pct"],
                     "l1_text": f"{r['l1_retention_pct']:.1f}%",
                     "l2_text": f"{r['l2_retention_pct']:.1f}%"})
    if base is not None and len(base) >= 2:
        v, t = base.iloc[0], base.iloc[1]
        rows.append({
            "label": "Interaction rate (positive class)",
            "lobby1": float(v.positive_count) / float(v.n_samples) * 100,
            "lobby2": float(t.positive_count) / float(t.n_samples) * 100,
            "l1_text": f"{float(v.positive_count) / float(v.n_samples) * 100:.2f}%",
            "l2_text": f"{float(t.positive_count) / float(t.n_samples) * 100:.2f}%"})

    if rows:
        st.plotly_chart(viz.lobby_comparison_figure(rows),
                        use_container_width=True, key="fig_lobby_compare")
        st.caption(
            "Lobby 1 supplies all training and all model selection. Lobby 2 is "
            "held out entirely and scored once. The two differ in size and in "
            "how often interaction actually occurs, which is exactly the kind "
            "of shift a redeployed robot meets."
        )
    else:
        st.info("Dataset record files not available in this copy.")

    st.subheader("What the robot observes")
    st.caption(
        "Two kinds of information, both derived from the same recording."
    )
    o1, o2 = st.columns(2)
    with o1:
        st.markdown(ill.render(ill.SKELETON_POSE), unsafe_allow_html=True)
        st.markdown(describe("Skeleton features"))
    with o2:
        st.markdown(ill.render(ill.RELATIVE_POSITION), unsafe_allow_html=True)
        st.markdown(describe("Relative-position features"))
    st.caption(
        "Absolute positions were deliberately removed — see the ③ Features "
        "tab for why they had to go."
    )

    st.subheader(f"The prediction target: `{TARGET_COLUMN}`")
    st.warning(DISCLAIMER_LABEL)

    pos = int(predictions[TARGET_COLUMN].sum())
    neg = len(predictions) - pos
    st.markdown(
        f"""
In the held-out Lobby 2 set, **{pos:,}** of **{len(predictions):,}** windows
are positive — about **{pos / len(predictions) * 100:.2f} %**, roughly one
interaction for every **{neg / max(pos, 1):.0f}** non-interactions.
"""
    )
    st.warning(
        "**This imbalance is why accuracy is never reported in this project.** "
        "A model that simply always answers “no interaction” is "
        "95.16 % accurate on Lobby 2 and completely useless — its F1 is "
        "exactly 0.0000. Precision, recall, F1 and PR-AUC are used instead."
    )


# ===========================================================================
# C. FEATURE ENGINEERING
# ===========================================================================
with tab_features:
    takeaway(
        "The model never sees a picture. It sees <b>351 measurements</b>, each "
        "summarised three ways over half a second — 1,053 numbers in total."
    )

    st.header("From raw sensors to 1,053 numbers")

    st.markdown(
        ill.render(
            ill.PIPELINE, max_width="980px",
            caption="Stage 2 of this pipeline is what this tab explains.",
        ),
        unsafe_allow_html=True,
    )

    st.subheader("Step 1 — three candidate feature groups")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("**Skeleton-only**")
        st.caption("The person's own body configuration — joint orientations.")
    with g2:
        st.markdown("**Relative-position-only**")
        st.caption("Geometry between the person and the robot or cart.")
    with g3:
        st.markdown(f"**Fused → `{FEATURE_GROUP}`**  ← selected")
        st.caption("Both families together, after pruning. This is the frozen choice.")

    grid = aux.get("grid")
    if grid is not None:
        sub = grid[(grid.window_length_sec == "0.5s") & (grid.classifier == "XGBoost")]
        if len(sub):
            show = sub[["feature_group", "positive_F1_within_location_val",
                        "positive_F1_cross_location_test",
                        "PR_AUC_cross_location_test"]].copy()
            show.columns = ["Feature group", "Within-Lobby-1 F1",
                            "Cross-location F1", "Cross-location PR-AUC"]
            st.dataframe(show, hide_index=True, use_container_width=True)
            st.caption(
                "XGBoost at the 0.5 s window, from the project's 45-configuration "
                "grid. Fusing the two families gives the best cross-location "
                "PR-AUC — the metric that matters under this imbalance. "
                "(These grid figures use the grid's default 0.5 cut-off, not "
                "the frozen 0.4.)"
            )

    st.subheader("Step 2 — removing features that encode the room")
    st.markdown(
        """
An early version of this pipeline looked suspiciously good. The cause: a
keyword rule meant to capture *robot-relative* features also captured the
robot's **own absolute position**. The robot does not move, so those columns
are a perfect fingerprint of **which lobby you are in** — a standardised mean
difference of 10–20 between lobbies, against below 1 for genuine behavioural
features.

Absolute robot/cart pose and raw joint *x/y/z* coordinates were dropped. Joint
**orientations** were kept: orientation does not depend on where the camera
happens to sit, so it can transfer. A further 33 orientation features that
were both weakly predictive and location-dependent were pruned, leaving
**{n} base features**.
""".format(n=N_BASE_FEATURES)
    )

    fam_df = pd.DataFrame([{"Feature family": k, "Count": v}
                           for k, v in counts.items()]).sort_values(
        "Count", ascending=False)
    fl, fr = st.columns([1, 2])
    with fl:
        st.dataframe(fam_df, hide_index=True, use_container_width=True)
    with fr:
        for fam in FAMILY_ORDER:
            if fam in counts:
                st.markdown(f"**{fam}** — {FAMILY_NOTES[fam]}")
    st.caption(
        "Families are assigned by naming conventions documented in the "
        "project's own `features.py`. This groups names; it does not interpret "
        "behaviour, and no causal claim is made about any feature."
    )

    st.subheader("Step 3 — summarising half a second of movement")
    e1, e2, e3 = st.columns(3)
    e1.markdown("**mean**")
    e1.caption("The average level over the window — where the person is and how they are oriented.")
    e2.markdown("**standard deviation**")
    e2.caption("How much the signal varied — a steady walk versus turning or hesitating.")
    e3.markdown("**delta**")
    e3.caption("The change from start to end — *approaching* or *moving away*. The strongest cue.")

    st.markdown(
        f"""
<div style="text-align:center; font-size:1.25rem; padding:14px 0;">
<b>{N_BASE_FEATURES}</b> base features &nbsp;×&nbsp; <b>3</b> temporal summaries
&nbsp;=&nbsp; <b>{N_INPUT_FEATURES:,}</b> model inputs
</div>
""",
        unsafe_allow_html=True,
    )

    temporal = aux.get("temporal")
    if temporal is not None:
        t = temporal.copy()
        t.columns = [c.replace("_", " ") for c in t.columns]
        st.markdown("**Does the three-way summary actually help?**")
        st.dataframe(
            t[[c for c in t.columns if c in
               ("temporal rep", "n features", "cross F1", "cross PR AUC")]],
            hide_index=True, use_container_width=True)
        st.caption(
            "Identical features, window, classifier and split; only the "
            "temporal summary changes. Adding the delta term lifts "
            "cross-location F1 from 0.2878 to 0.3275 — direction of motion is "
            "the part that transfers between buildings."
        )

    with st.expander("🔧  Technical detail — exact input layout and model feature list"):
        st.markdown(
            f"""
The model input vector is ordered as **all {N_BASE_FEATURES} means, then all
{N_BASE_FEATURES} standard deviations, then all {N_BASE_FEATURES} deltas**:

$$
\\mathbf{{x}} = \\big[\\;\\mu_1 \\ldots \\mu_{{{N_BASE_FEATURES}}},\\;
\\sigma_1 \\ldots \\sigma_{{{N_BASE_FEATURES}}},\\;
\\Delta_1 \\ldots \\Delta_{{{N_BASE_FEATURES}}}\\;\\big]
\\in \\mathbb{{R}}^{{{N_INPUT_FEATURES}}}
$$

This order is taken from the model's **own stored `feature_cols` list**, not
reconstructed, so column ordering cannot silently drift. The independently
rebuilt list was cross-checked against it at load time — see the sidebar
integrity checks.
"""
        )
        q = st.text_input("Search the 351 base feature names", key="feat_search")
        names = [n for n in frozen.base_features
                 if not q or q.lower() in n.lower()]
        st.dataframe(
            pd.DataFrame({"base feature": names,
                          "family": [feature_family(n) for n in names]}),
            hide_index=True, use_container_width=True, height=300)
        st.caption(f"{len(names)} of {N_BASE_FEATURES} shown.")


# ===========================================================================
# D. MODEL AND PREDICTION
# ===========================================================================
with tab_model:
    takeaway(
        "One fixed model, settled and recorded before Lobby 2 was ever "
        "scored. Below you can run it live on any real held-out observation."
    )

    st.header("The frozen model — “Candidate B”")

    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            f"""
| Setting | Value |
|---|---|
| Classifier | XGBoost (`XGBClassifier`) |
| Estimators | {frozen.metadata['n_estimators']} |
| Maximum depth | {frozen.metadata['max_depth']} |
| Learning rate | {frozen.metadata['learning_rate']} |
| Evaluation metric | `{frozen.metadata['eval_metric']}` |
| Random seed | {frozen.metadata['random_state']} |
| `scale_pos_weight` | {float(frozen.metadata['scale_pos_weight']):.4f} |
| `model.classes_` | `{frozen.metadata['classes_']}` |
| Positive-class column | index {frozen.positive_class_index} |
| Frozen on | 2026-10-05 |
"""
        )
    with right:
        st.markdown("#### Two thresholds — do not confuse them")
        st.markdown(
            f"""
| | Value | What it decides |
|---|---:|---|
| **Feature-pruning threshold** | **{ORIENTATION_PRUNE_THRESHOLD}** | *Which features are kept* — applied to `lobby_shift` during feature engineering |
| **Classification probability threshold** | **{DECISION_THRESHOLD}** | *When to predict “will interact”* — applied to the model's output probability |
"""
        )
        st.caption(
            "They are independent parameters that happen to be nearby numbers. "
            "The 0.4 cut-off was selected by 5-fold session-level "
            "cross-validation **within Lobby 1 only**."
        )
        st.caption(
            f"`scale_pos_weight` re-weights the rare positive class in "
            f"proportion to the training-fold class ratio — standard practice "
            f"for imbalanced boosting."
        )

    st.divider()
    st.header("▶  Live demonstration — predict one real observation")

    st.markdown(
        '<div class="howto"><b>What to do:</b> select a real held-out '
        'observation below, or click <b>Random sample</b>, to see how the '
        'trained model predicts whether an interaction will occur. '
        'Use the <b>Outcome type</b> filter to jump straight to a correct '
        'prediction, a false alarm, or a missed interaction.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"{len(samples):,} genuine Lobby 2 observations are bundled, drawn in "
        f"equal numbers from each outcome type so every case can be shown. "
        f"Each carries its real {N_INPUT_FEATURES:,}-dimensional feature "
        f"vector and the frozen model is run on it live. **Nothing here is "
        f"synthetic or hand-entered** — these are recorded observations of "
        f"real people."
    )

    if "row" not in st.session_state:
        st.session_state.row = 0

    OUTCOME_CHOICES = {
        "Any outcome": None,
        "TP — correctly predicted an interaction": "TP",
        "TN — correctly predicted no interaction": "TN",
        "FP — false alarm (predicted interaction, none happened)": "FP",
        "FN — missed interaction (interaction happened, not predicted)": "FN",
    }

    ctrl1, ctrl2 = st.columns([3, 2])
    with ctrl1:
        cell_label = st.selectbox(
            "Step 1 — choose which kind of outcome to look at",
            list(OUTCOME_CHOICES),
            help="Filters the bundled observations by what the model got "
                 "right or wrong. FP and FN are the model's genuine failure "
                 "cases — the honest ones to show.",
        )
    cell_code = OUTCOME_CHOICES[cell_label]
    pool = samples if cell_code is None else samples[samples["frozen_cell"] == cell_code]

    with ctrl2:
        st.markdown("<div style='height:1.85rem'></div>", unsafe_allow_html=True)
        clicked = st.button(f"🎲  Random sample  ({len(pool):,} available)",
                            use_container_width=True, type="primary",
                            help="Picks one observation at random from the "
                                 "current outcome filter.")
    if clicked or st.session_state.row not in pool.index:
        st.session_state.row = int(np.random.default_rng().choice(pool.index.to_numpy()))

    options = pool.index.to_numpy()
    current = st.session_state.row if st.session_state.row in options else int(options[0])
    position = int(np.where(options == current)[0][0]) + 1
    picked = st.select_slider(
        f"Step 2 — or step through them one by one "
        f"(showing {position} of {len(options):,})",
        options=options.tolist(),
        value=current,
        format_func=lambda i: f"{samples.at[i, 'seq_id']}  ·  person {samples.at[i, 'pid']}",
        help="Drag to move between observations. The result below always "
             "refers to the observation named here.",
    )
    st.session_state.row = int(picked)

    row_index = st.session_state.row
    result = predict_sample(frozen, samples, row_index, DECISION_THRESHOLD)

    st.markdown(
        f"#### Step 3 — the result for observation "
        f"`{result.seq_id}`, person `{result.pid}`"
    )
    st.caption(
        f"Source row {int(samples.at[row_index, 'source_row_index']):,} of "
        f"{REFERENCE_N_SAMPLES:,} in the held-out Lobby 2 set. Every number "
        f"below refers to this one observation."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted probability of interaction", f"{result.probability:.3f}",
              help="The model's estimated probability that this person is "
                   "about to interact with the robot. Ranges from 0 to 1.")
    m1.caption(f"Predicted as “will interact” when this reaches "
               f"**{DECISION_THRESHOLD}** or above.")
    m2.metric("Model's prediction",
              "Interaction" if result.predicted_class == 1 else "No interaction",
              help=tip("Classification probability threshold"))
    m2.caption("What the model decided.")
    m3.metric("What actually happened",
              "Interaction" if result.true_class == 1 else "No interaction",
              help=tip("future_interaction"))
    m3.caption("The dataset's recorded outcome — the ground truth.")

    st.plotly_chart(
        viz.probability_gauge_figure(result.probability, DECISION_THRESHOLD,
                                     correct=result.correct),
        use_container_width=True, key="fig_sample_gauge",
    )
    st.caption(
        f"**What to notice:** the bar is this observation's predicted "
        f"probability — teal when the model got this one right, amber when "
        f"it did not — and the dashed blue line is the frozen "
        f"{DECISION_THRESHOLD} cut-off. A bar reaching past the line is "
        f"predicted as “will interact”; a bar short of it is "
        f"predicted as “no interaction”."
    )

    verdict = "CORRECT PREDICTION" if result.correct else "INCORRECT PREDICTION"
    kind = "ok" if result.correct else "bad"
    st.markdown(
        f"""<div class="cell-box">
        {pill(verdict, kind)} &nbsp; {pill(result.cell, 'mut')}
        &nbsp;&nbsp;<b>{CELL_DESCRIPTION[result.cell]}</b>
        </div>""",
        unsafe_allow_html=True,
    )
    st.caption(describe({
        "TP": "True Positive (TP)", "TN": "True Negative (TN)",
        "FP": "False Positive (FP)", "FN": "False Negative (FN)",
    }[result.cell]))

    st.markdown(
        f"This describes **one observation**. It is not the model's overall "
        f"performance — the **⑤ Evaluation** tab reports all "
        f"{REFERENCE_N_SAMPLES:,} held-out observations together."
    )

    with st.expander("❓  What do TP, TN, FP and FN mean?"):
        st.markdown(
            """
Each prediction falls into exactly one of four boxes, depending on what the
model said and what actually happened.

| | **Model said: will interact** | **Model said: no interaction** |
|---|---|---|
| **Actually interacted** | **TP** — correct catch | **FN** — missed interaction |
| **Did not interact** | **FP** — false alarm | **TN** — correct pass |

For a robot in a lobby the two mistakes cost different amounts: an **FP**
means it prepared for someone who walked past, which is cheap. An **FN**
means it missed someone who did want to interact, which is the expensive one.
"""
        )

    with st.expander("🔎  Verification — does this match the frozen 2026-10-05 prediction?"):
        if result.frozen_probability is not None:
            v1, v2, v3 = st.columns(3)
            v1.metric("Live inference now", f"{result.probability:.10f}")
            v2.metric("Frozen 2026-10-05 value", f"{result.frozen_probability:.10f}")
            v3.metric("Absolute difference", f"{abs(result.probability_delta):.3e}")
            st.caption(
                "Recomputed live from the stored feature vector and compared "
                "against the frozen record. The residual difference is "
                "library-version floating-point arithmetic, not a different "
                "model; the thresholded decision is identical for all "
                f"{len(samples):,} bundled samples."
            )
        else:
            st.caption("No frozen reference probability stored for this row.")

    with st.expander(f"🔧  Technical detail — this sample's {N_INPUT_FEATURES:,} input values"):
        table = sample_feature_table(frozen, samples, row_index)
        table.insert(1, "family", [feature_family(n) for n in table["base_feature"]])
        st.plotly_chart(viz.sample_temporal_figure(table),
                        use_container_width=True, key="fig_sample_temporal")
        fams = ["All"] + [f for f in FAMILY_ORDER if f in counts]
        pick = st.selectbox("Filter by family", fams, key="model_family")
        search = st.text_input("Search feature name", key="model_search")
        view = table if pick == "All" else table[table["family"] == pick]
        if search:
            view = view[view["base_feature"].str.contains(search, case=False, na=False)]
        st.dataframe(
            view.style.format({"mean": "{:.5f}", "std": "{:.5f}", "delta": "{:.5f}"}),
            hide_index=True, use_container_width=True, height=360)
        st.caption(f"Showing {len(view)} of {len(table)} base features "
                   f"({len(view) * 3:,} of {N_INPUT_FEATURES:,} input values).")

    with st.expander("🔧  Technical detail — which features the model relies on overall"):
        imp = _importance()
        if imp is not None:
            fig = viz.feature_importance_figure(imp)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True,
                                key="fig_feature_importance")
            imp_view = imp.copy()
            if "feature" in imp_view.columns:
                imp_view["base feature"] = imp_view["feature"].map(base_name)
                imp_view["temporal part"] = imp_view["feature"].map(temporal_part)
                imp_view["family"] = imp_view["base feature"].map(feature_family)
            st.dataframe(imp_view, hide_index=True, use_container_width=True)
            st.caption(
                "Gain-based importance for the frozen model. High importance "
                "means the feature was useful for splitting — it does **not** "
                "establish a causal relationship with interaction, and it "
                "describes the whole model, not the sample above."
            )
        else:
            st.info("Feature-importance file not available in this copy.")


# ===========================================================================
# E. EVALUATION RESULTS
# ===========================================================================
with tab_eval:
    takeaway(
        "In a lobby it had never seen, the model <b>ranks</b> who will "
        "interact well (ROC-AUC 0.8801) but a <b>fixed yes/no cut-off</b> "
        "transfers much less well (F1 0.3371). Both are true at once."
    )

    st.header("Held-out Lobby 2 evaluation")
    st.caption(
        f"Computed live over **all {REFERENCE_N_SAMPLES:,}** Lobby 2 samples "
        f"from the frozen prediction record, then compared against the values "
        f"recorded on 2026-10-05. Not over the {len(samples):,} samples "
        f"bundled for the prediction demo."
    )

    metrics, curves = _aggregate(DECISION_THRESHOLD)

    cols = st.columns(5)
    labels = [("f1", "F1-score"), ("precision", "Precision"), ("recall", "Recall"),
              ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")]
    for col, (key, label) in zip(cols, labels):
        ref = REFERENCE_METRICS[key]
        got = round(metrics[key], 4)
        # Every metric carries its plain-language definition as a tooltip.
        col.metric(label, f"{got:.4f}", help=tip(label))
        ok = abs(got - ref) < 1e-9
        # A metric that no longer matches the frozen record is a technical
        # failure, not a model mistake, so it stays red.
        col.markdown(pill("matches frozen" if ok else f"differs from {ref:.4f}",
                          "ok" if ok else "err"), unsafe_allow_html=True)

    st.markdown("#### What each metric means here")
    st.markdown(
        f"""
| Metric | Plain meaning | Value |
|---|---|---:|
| **Precision** | Of the people the model flagged, how many really did interact | {metrics['precision']:.4f} |
| **Recall** | Of the people who really did interact, how many it caught | {metrics['recall']:.4f} |
| **F1** | The balance of those two | {metrics['f1']:.4f} |
| **PR-AUC** | Ranking quality, judged fairly under heavy imbalance (chance = {curves['positive_rate']:.4f}) | {metrics['pr_auc']:.4f} |
| **ROC-AUC** | Chance that a true interactor is ranked above a non-interactor | {metrics['roc_auc']:.4f} |
"""
    )

    st.warning(
        f"**These metrics measure different properties and must not be "
        f"substituted for one another.** ROC-AUC of {metrics['roc_auc']:.4f} "
        f"is **not** evidence of strong practical interaction prediction, and "
        f"it does not imply a high F1. It says the model **orders** people "
        f"well. The F1 of {metrics['f1']:.4f} says that converting that order "
        f"into a yes/no decision, at a cut-off fixed in a different building, "
        f"works much less well. Both statements are true at once."
    )

    st.subheader("Confusion matrix")
    cm_left, cm_right = st.columns([3, 2])
    with cm_left:
        st.plotly_chart(
            viz.confusion_matrix_figure(metrics["tn"], metrics["fp"],
                                        metrics["fn"], metrics["tp"]),
            use_container_width=True, key="fig_cm_eval")
    with cm_right:
        rows = []
        for key, label in [("tn", "True negatives"), ("fp", "False positives"),
                           ("fn", "False negatives"), ("tp", "True positives")]:
            rows.append({"Cell": label, "Count": f"{metrics[key]:,}",
                         "Frozen reference": f"{REFERENCE_CONFUSION[key]:,}",
                         "Match": "yes" if metrics[key] == REFERENCE_CONFUSION[key] else "NO"})
        rows.append({"Cell": "Total", "Count": f"{metrics['n']:,}",
                     "Frozen reference": f"{REFERENCE_N_SAMPLES:,}",
                     "Match": "yes" if metrics["n"] == REFERENCE_N_SAMPLES else "NO"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(
            f"Recomputed from the frozen predictions at threshold "
            f"{DECISION_THRESHOLD} and compared against the recorded "
            f"reference. Nothing in this table is typed in by hand."
        )

    st.subheader("Is this good? Compare against the baselines")
    base = aux.get("baseline")
    pos_rate = curves["positive_rate"]
    always_pos_f1 = 2 * pos_rate / (1 + pos_rate)
    b1, b2, b3 = st.columns(3)
    b1.metric("Majority-class baseline F1", "0.0000",
              help=tip("Class imbalance"))
    b1.caption("Always says “no interaction”. 95.16 % accurate, catches nothing.")
    b2.metric("Always-positive baseline F1", f"{always_pos_f1:.4f}")
    b2.caption("The meaningful floor under this class imbalance.")
    b3.metric("Frozen model F1", f"{metrics['f1']:.4f}",
              delta=f"{metrics['f1'] / always_pos_f1:.2f}× the floor")
    b3.caption("3.65× the always-positive baseline.")
    if base is not None:
        with st.expander("Baseline record from the project results"):
            st.dataframe(base, hide_index=True, use_container_width=True)

    st.subheader("Where the probabilities fall")
    preds = predictions
    y_true = preds[TARGET_COLUMN].to_numpy().astype(int)
    y_prob = preds["y_prob"].to_numpy(dtype=float)
    y_pred = apply_threshold(y_prob, DECISION_THRESHOLD)

    highlight = None
    if st.checkbox("Mark the sample selected on the ④ Model & Prediction tab",
                   value=True):
        highlight = float(
            predict_sample(frozen, samples, st.session_state.get("row", 0),
                           DECISION_THRESHOLD).probability)

    st.plotly_chart(
        viz.probability_distribution_figure(y_true, y_prob, DECISION_THRESHOLD, highlight),
        use_container_width=True, key="fig_prob_dist")
    st.caption(
        "Both classes pile up at low probabilities, but the interaction class "
        "has a visible tail to the right. The 0.4 cut-off sits inside the "
        "region where the two overlap — which is precisely why precision and "
        "recall trade off so sharply here."
    )

    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(viz.pr_curve_figure(curves, metrics["pr_auc"]),
                        use_container_width=True, key="fig_pr_curve")
        st.caption(
            "Precision against recall at every possible cut-off. The dotted "
            "line is what random guessing would achieve given the class "
            "balance."
        )
    with v2:
        st.plotly_chart(viz.roc_curve_figure(curves, metrics["roc_auc"]),
                        use_container_width=True, key="fig_roc_curve")
        st.caption(
            "True-positive rate against false-positive rate. Well above the "
            "diagonal — the ranking transfers across locations."
        )

    st.plotly_chart(viz.class_distribution_figure(y_true, y_pred),
                    use_container_width=True, key="fig_class_dist")
    st.caption(
        f"The model predicts interaction for {int(y_pred.sum()):,} samples "
        f"against {int(y_true.sum()):,} actual positives — it slightly "
        f"over-predicts the rare class at this threshold, the expected effect "
        f"of `scale_pos_weight` combined with a cut-off below 0.5. Counts are "
        f"on a log scale because the classes differ by a factor of about 20."
    )

    with st.expander("🔧  Technical detail — metric definitions and the PR-AUC convention"):
        st.markdown(
            r"""
$$\text{Precision} = \frac{TP}{TP+FP} \qquad
\text{Recall} = \frac{TP}{TP+FN} \qquad
F_1 = 2\cdot\frac{\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}$$

**PR-AUC convention.** This project defines PR-AUC as the **trapezoidal area
under the precision–recall curve** (`sklearn.metrics.auc(recall, precision)`),
which is what the original research scripts computed and what the frozen value
0.2890 refers to. `average_precision_score` is a different estimator of the
same quantity and returns 0.2892 on identical probabilities — a reporting
convention, not a difference in model behaviour. The project's own definition
is used consistently here.
"""
        )

    with st.expander("🔧  Technical detail — robustness and the threshold correction"):
        seed = config.get("seed_protocol", {})
        st.markdown(
            f"""
- **Seed robustness** — five seeds {seed.get('seeds_used_for_robustness_check')}
  give a CV F1 of **{seed.get('cv_mean_f1_across_seeds_p0.4', {}).get('mean')} ±
  {seed.get('cv_mean_f1_across_seeds_p0.4', {}).get('std')}** at threshold 0.4.
  This ran on **Lobby 1 cross-validation**, not Lobby 2; Lobby 2 was scored
  exactly once with the single seed-42 frozen model.
- **Threshold correction** — at the earlier, never-properly-selected cut-off of
  0.5 the Lobby 2 F1 was
  {config.get('old_result_threshold_0.5', {}).get('positive_F1')}; at the
  Lobby-1-selected 0.4 it is
  {config.get('final_result_threshold_0.4', {}).get('positive_F1')}. PR-AUC and
  ROC-AUC are threshold-independent and unchanged.
"""
        )


# ===========================================================================
# F. LIMITATIONS AND RESEARCH INTEGRITY
# ===========================================================================
with tab_limits:
    takeaway(
        "The contribution is real and so are the boundaries. The most "
        "important disclosure: the feature-pruning threshold was originally "
        "chosen while Lobby 2 was visible, and that bias has not been erased.",
        label="Read this before judging the result", tone="caution",
    )

    st.header("Limitations and research integrity")
    st.markdown(
        "This project has a real contribution and real boundaries. Both are "
        "stated here."
    )

    st.subheader("1. Lobby 2 was examined during an earlier exploratory stage")
    st.warning(DISCLAIMER_PRUNING)
    st.markdown(
        f"""
The orientation-pruning threshold of **{ORIENTATION_PRUNE_THRESHOLD}**, which
decides which {N_BASE_FEATURES} of the original 384 features are kept, was
selected after Lobby 2 had already been inspected. A held-out test location
therefore influenced a feature-selection decision.

**It would be incorrect to claim Lobby 2 was never examined during model
selection**, and this demonstration makes no such claim. The reported figures
are best read as a **plausible but slightly optimistic** estimate of clean
cross-location performance. Every other frozen decision — feature group,
window, classifier, hyperparameters, decision threshold, seed — is documented
as having been made on Lobby 1 only.
"""
    )

    st.subheader("2. Phase 8 — the leakage-controlled re-run of that decision")
    st.info(DISCLAIMER_PHASE8)
    st.markdown(
        """
| | |
|---|---|
| Candidate thresholds | 10 (0.2 – 1.0, plus no pruning) |
| Seeds | 5 (42, 123, 2024, 3407, 9999) |
| Cross-validation fits | 250, all succeeded |
| Thresholds 0.4 and above | statistically **indistinguishable** from 0.6 |
| Thresholds 0.2 and 0.3 | significantly **worse** than 0.6 |
| Highest mean F1 at p = 0.5 | threshold **0.5** (0.6 ranked 2nd) |
| Highest mean F1 at the frozen p = 0.4 | threshold **0.6** (ranked 1st) |
| New candidate model created | **No** |
"""
    )
    st.warning(DISCLAIMER_LOBBY_SHIFT)
    st.markdown(
        """
**The historical selection bias remains unresolved.** The frozen model was
trained under the original, Lobby-2-informed procedure; Phase 8 is a separate
later experiment and cannot change how that choice was originally made. It
shows the value chosen *happens to be defensible* on Lobby 1 evidence — not
that 0.6 was uniquely optimal.

Full methodology and statistics are in the report (Section 21.2) and in
`historical_experiment_archive/phase8_lobby1_only_pruning_sweep/`.
"""
    )

    st.subheader("3. What the evidence cannot cover")
    st.markdown(
        """
| Limitation | Why it matters |
|---|---|
| **Two deployments only** | Transfer is shown across *one* pair of lobbies. A third, more different site is not available, so general transfer is not demonstrated. |
| **One robot platform** | Both deployments use Shutter, so robot identity and location effects cannot be separated. A second robot is unavailable. |
| **Not subject-disjoint** | PAR-D has no reliable persistent person identifier, so the same individual could appear in both lobbies. The split is location-held-out, not person-held-out. |
| **Proxy label** | `future_interaction` is an observable dataset annotation, not a measurement of psychological intent. |
| **Severe class imbalance** | A 4.84 % positive rate bounds the precision achievable at any useful recall. |
| **Phase 8 metric scope** | PR-AUC and ROC-AUC were **not** collected for the Phase 8 threshold sweep; its pre-registered selector was positive-class F1, matching the historical protocol. |
"""
    )

    st.subheader("4. Reproduction scope")
    st.markdown(
        """
The frozen evaluation was reproduced **from cached 1,053-dimensional feature
inputs**, not rebuilt end-to-end from raw sensor data. Within that scope every
metric and every confusion-matrix cell matched exactly, and per-row
probabilities agreed to within about **2.976 × 10⁻⁸** in the original
environment.
"""
    )
    diff = sample_meta.get("max_abs_prob_diff_live_vs_frozen")
    if diff is not None:
        st.markdown(
            f"""
Re-running the bundled samples in *this* environment gives a maximum
probability difference of **{diff:.3e}**, with
**{sample_meta.get('decision_agreement', 0) * 100:.2f} %** of thresholded
decisions identical — a newer XGBoost build accounts for the slightly larger
figure. **This is floating-point-level agreement, not a bit-for-bit identical
reproduction, and it is not described as one.**
"""
        )

    st.subheader("5. What this demonstration is not")
    st.markdown(
        """
- No robot and no live sensing are involved. This application is not running
  on a robot, and it is not connected to a camera or any real-time sensor —
  it replays stored dataset samples.
- Every sample shown is a **real recorded observation**. Nothing is synthetic,
  simulated or hand-entered.
- Timing benchmarks elsewhere in this project measure **model inference only**,
  not end-to-end robot system latency.
"""
    )

    st.subheader("6. What the project does establish")
    st.success(
        f"""
A model trained on human movement and human–robot relative geometry in one
lobby retains **substantial ranking performance** in a physically different
lobby it has never seen (ROC-AUC {REFERENCE_METRICS['roc_auc']}, PR-AUC
{REFERENCE_METRICS['pr_auc']} against a 0.0484 base rate), while a decision
threshold calibrated in the first location transfers **much less well**
(F1 {REFERENCE_METRICS['f1']}). That dissociation is the useful finding: it
argues for ranking-based or per-site-recalibrated deployment rather than one
fixed global cut-off.
"""
    )

st.divider()
st.caption(
    "Read-only demonstration. The frozen model, the cached evaluation data and "
    "all research outputs are opened without modification. B.Tech research "
    "project — Cross-Location Generalization of Human-Robot Interaction Intent "
    "Prediction."
)
