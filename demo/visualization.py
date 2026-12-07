"""
Plotly figures for the demonstration application.

The visual language is deliberately restrained: one sequential colour ramp for
the confusion matrix, one two-colour categorical pair for class comparisons,
and a single accent for the decision threshold.  Figures are theme-neutral so
they remain readable in Streamlit's light and dark themes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import DECISION_THRESHOLD

# Brand-neutral palette: blue = negative/no-interaction, amber = positive.
# ---------------------------------------------------------------------------
# Semantic palette — one meaning per colour, used identically everywhere.
#
#   navy    headings and primary text
#   blue    informational content, methodology, workflow, the 0.4 threshold
#   teal    correct predictions (TP/TN), successful checks, positive results
#   amber   incorrect predictions (FP/FN), limitations, caveats, cautions
#   grey    supporting and secondary detail
#
# Red is deliberately absent: it is reserved for genuine application errors
# (a missing artifact, a failed integrity check) so that a real technical
# failure stays distinguishable from a model mistake or a research caveat.
# ---------------------------------------------------------------------------
COLOR_NAVY = "#2B4A6F"
COLOR_BLUE = "#4C78A8"
COLOR_TEAL = "#2A9D8F"
COLOR_AMBER = "#E4A33A"
COLOR_AMBER_DARK = "#B07C16"   # amber text on a light background
COLOR_MUTED = "#8A94A6"
GRID = "rgba(138,148,166,0.25)"

# Class series keep a fixed pairing throughout: the negative ("no
# interaction") class is blue and the positive ("interaction") class is teal.
COLOR_NEG = COLOR_BLUE
COLOR_POS = COLOR_TEAL
# The decision threshold is methodology, so it is blue wherever it appears.
COLOR_THRESHOLD = COLOR_BLUE

LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(size=13),
    margin=dict(l=60, r=24, t=48, b=52),
    hovermode="closest",
)


def _style(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(**LAYOUT, height=height)
    if title:
        fig.update_layout(title=dict(text=title, x=0.0, xanchor="left", font=dict(size=15)))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------
def confusion_matrix_figure(tn: int, fp: int, fn: int, tp: int) -> go.Figure:
    """2x2 confusion matrix, coloured by whether the prediction was right.

    Correct cells (TN, TP) are teal and mistakes (FP, FN) are amber, matching
    the meaning those colours carry everywhere else in the application. Teal
    and amber differ in hue *and* in lightness, so the distinction survives
    greyscale printing and the common forms of colour blindness; every cell
    also carries its label, its count and its row percentage, so nothing is
    conveyed by colour alone.

    Opacity encodes the *row-normalised* rate rather than the raw count: with
    50,252 true negatives against 971 true positives, scaling by count would
    render the three smaller cells invisible.
    """
    counts = np.array([[tn, fp], [fn, tp]], dtype=float)
    row_totals = counts.sum(axis=1, keepdims=True)
    rates = np.divide(counts, row_totals, out=np.zeros_like(counts),
                      where=row_totals > 0)

    labels = [["TN", "FP"], ["FN", "TP"]]
    # (red, green, blue) for teal and amber, so opacity can be varied per cell.
    rgb = {"correct": "42,157,143", "mistake": "228,163,58"}
    kind = [["correct", "mistake"], ["mistake", "correct"]]
    x_titles = ["Predicted:<br>no interaction", "Predicted:<br>interaction"]
    y_titles = ["Actual:<br>no interaction", "Actual:<br>interaction"]

    fig = go.Figure()
    for i in range(2):
        for j in range(2):
            rate = float(rates[i, j])
            alpha = 0.14 + 0.72 * rate           # keep faint cells visible
            fig.add_shape(
                type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                line=dict(color="white", width=3),
                fillcolor=f"rgba({rgb[kind[i][j]]},{alpha:.3f})", layer="below",
            )
            # White text is only legible on the deep teal fills. Amber is a
            # light hue, so even a strong amber cell keeps dark text.
            on_dark = kind[i][j] == "correct" and rate > 0.60
            strong = "white" if on_dark else COLOR_NAVY
            soft = "rgba(255,255,255,0.85)" if on_dark else COLOR_MUTED
            fig.add_annotation(
                x=j, y=i - 0.16, text=f"<b>{labels[i][j]}</b>", showarrow=False,
                font=dict(size=15, color=strong),
            )
            fig.add_annotation(
                x=j, y=i + 0.04, text=f"{int(counts[i, j]):,}", showarrow=False,
                font=dict(size=15, color=strong),
            )
            fig.add_annotation(
                x=j, y=i + 0.24, text=f"{rate * 100:.1f}% of row",
                showarrow=False, font=dict(size=11, color=soft),
            )

    fig.update_xaxes(range=[-0.5, 1.5], tickvals=[0, 1], ticktext=x_titles,
                     showgrid=False, zeroline=False)
    fig.update_yaxes(range=[1.5, -0.5], tickvals=[0, 1], ticktext=y_titles,
                     showgrid=False, zeroline=False)
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)")
    return _style(
        fig, height=340,
        title="Confusion matrix — teal = correct, amber = mistake "
              "(shading = share of that row)",
    )


# ---------------------------------------------------------------------------
# Probability distribution
# ---------------------------------------------------------------------------
def probability_distribution_figure(
    y_true, y_prob, threshold: float = DECISION_THRESHOLD, highlight: float | None = None
) -> go.Figure:
    """Predicted-probability histogram, split by ground-truth class.

    The two classes are plotted on a log-scaled count axis because the
    negative class outnumbers the positive one roughly 20 : 1.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0, 1, 51)

    fig = go.Figure()
    for label, name, color in (
        (0, "Actual: no interaction", COLOR_NEG),
        (1, "Actual: interaction", COLOR_POS),
    ):
        fig.add_trace(
            go.Histogram(
                x=y_prob[y_true == label],
                xbins=dict(start=0, end=1, size=bins[1] - bins[0]),
                name=name,
                marker_color=color,
                opacity=0.75,
                hovertemplate=f"{name}<br>p = %{{x:.2f}}<br>count %{{y:,}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(type="log", title="Number of samples (log scale)")
    fig.update_xaxes(title="Predicted probability of interaction", range=[0, 1])

    fig.add_vline(
        x=threshold,
        line=dict(color=COLOR_THRESHOLD, width=2, dash="dash"),
        annotation_text=f"decision threshold = {threshold}",
        annotation_position="top right",
    )
    if highlight is not None:
        fig.add_vline(x=highlight, line=dict(color=COLOR_NAVY, width=2))
        fig.add_annotation(
            x=highlight, y=1.0, yref="paper", text="selected sample",
            showarrow=False, yshift=-2, font=dict(color=COLOR_NAVY, size=12),
        )
    return _style(fig, height=380, title="Predicted probability distribution by true class")


# ---------------------------------------------------------------------------
# Class distribution
# ---------------------------------------------------------------------------
def class_distribution_figure(y_true, y_pred) -> go.Figure:
    """Actual versus predicted class counts."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    categories = ["No interaction", "Interaction"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=categories, y=[int((y_true == 0).sum()), int((y_true == 1).sum())],
        name="Actual", marker_color=COLOR_NEG,
        text=[f"{int((y_true == 0).sum()):,}", f"{int((y_true == 1).sum()):,}"],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        x=categories, y=[int((y_pred == 0).sum()), int((y_pred == 1).sum())],
        name="Predicted", marker_color=COLOR_POS,
        text=[f"{int((y_pred == 0).sum()):,}", f"{int((y_pred == 1).sum()):,}"],
        textposition="outside",
    ))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(type="log", title="Number of samples (log scale)")
    return _style(fig, height=350, title="Actual vs predicted class distribution")


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------
def pr_curve_figure(curves: dict, pr_auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curves["recall"], y=curves["precision"], mode="lines",
        line=dict(color=COLOR_NEG, width=2), name=f"PR curve (AUC = {pr_auc:.4f})",
        hovertemplate="recall %{x:.3f}<br>precision %{y:.3f}<extra></extra>",
    ))
    base = curves["positive_rate"]
    fig.add_hline(
        y=base, line=dict(color=COLOR_MUTED, width=1.5, dash="dot"),
        annotation_text=f"random baseline = {base:.4f}", annotation_position="top right",
    )
    fig.update_xaxes(title="Recall", range=[0, 1])
    fig.update_yaxes(title="Precision", range=[0, 1])
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    return _style(fig, height=360, title="Precision-recall curve (held-out Lobby 2)")


def roc_curve_figure(curves: dict, roc_auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curves["fpr"], y=curves["tpr"], mode="lines",
        line=dict(color=COLOR_BLUE, width=2), name=f"ROC curve (AUC = {roc_auc:.4f})",
        hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Chance",
        line=dict(color=COLOR_MUTED, width=1.5, dash="dot"), hoverinfo="skip",
    ))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1])
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    return _style(fig, height=360, title="ROC curve (held-out Lobby 2)")


# ---------------------------------------------------------------------------
# Single-sample gauge
# ---------------------------------------------------------------------------
def probability_gauge_figure(prob: float, threshold: float = DECISION_THRESHOLD,
                             correct: bool | None = None) -> go.Figure:
    """Horizontal bar placing one sample's probability against the threshold.

    When the outcome is known the bar follows the application's convention:
    teal for a correct prediction, amber for a mistake. The threshold itself
    is methodology, so it is always the blue dashed line.
    """
    if correct is None:
        color = COLOR_BLUE
    else:
        color = COLOR_TEAL if correct else COLOR_AMBER
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[prob], y=[""], orientation="h", marker_color=color, width=0.45,
        hovertemplate=f"p = {prob:.4f}<extra></extra>", showlegend=False,
    ))
    fig.add_vline(
        x=threshold, line=dict(color=COLOR_THRESHOLD, width=2, dash="dash"),
        annotation_text=f"decision threshold {threshold}",
        annotation_position="top",
    )
    fig.update_xaxes(range=[0, 1], title="Predicted probability of interaction")
    fig.update_yaxes(showticklabels=False)
    fig.update_layout(margin=dict(l=10, r=24, t=42, b=52))
    return _style(fig, height=160)


# ---------------------------------------------------------------------------
# Dataset panel
# ---------------------------------------------------------------------------
def lobby_comparison_figure(rows: list[dict]) -> go.Figure:
    """Side-by-side comparison of the two deployments.

    Each quantity is plotted on its own normalised sub-bar because sessions,
    tracks and percentages share no common scale; the printed value is the
    real one.
    """
    labels = [r["label"] for r in rows]
    l1 = [r["lobby1"] for r in rows]
    l2 = [r["lobby2"] for r in rows]
    scale = [max(a, b) if max(a, b) else 1 for a, b in zip(l1, l2)]
    l1n = [a / s for a, s in zip(l1, scale)]
    l2n = [b / s for b, s in zip(l2, scale)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=l1n, orientation="h", name="Lobby 1  (training)",
        marker_color=COLOR_NEG,
        text=[r["l1_text"] for r in rows], textposition="auto",
        hovertemplate="Lobby 1<br>%{y}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=labels, x=l2n, orientation="h", name="Lobby 2  (held-out test)",
        marker_color=COLOR_POS,
        text=[r["l2_text"] for r in rows], textposition="auto",
        hovertemplate="Lobby 2<br>%{y}<extra></extra>",
    ))
    fig.update_layout(barmode="group",
                      legend=dict(orientation="h", y=1.14, x=0))
    fig.update_xaxes(showticklabels=False, title="", range=[0, 1.18])
    fig.update_yaxes(title="", automargin=True, autorange="reversed")
    return _style(fig, height=330,
                  title="The two deployments side by side "
                        "(bars scaled per row; printed values are actual)")


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def feature_importance_figure(df: pd.DataFrame, top_n: int = 15) -> go.Figure | None:
    """Horizontal bar chart of the frozen model's top feature importances."""
    if df is None or df.empty:
        return None
    name_col = next((c for c in df.columns if df[c].dtype == object), df.columns[0])
    num_cols = [c for c in df.columns if c != name_col and pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        return None
    value_col = num_cols[0]

    sub = df.nlargest(top_n, value_col).sort_values(value_col)
    fig = go.Figure(go.Bar(
        x=sub[value_col], y=sub[name_col], orientation="h",
        marker_color=COLOR_BLUE,
        hovertemplate="%{y}<br>importance %{x:.4f}<extra></extra>",
    ))
    fig.update_xaxes(title=f"Importance ({value_col})")
    fig.update_yaxes(title="", automargin=True)
    return _style(fig, height=max(320, 22 * len(sub) + 110),
                  title=f"Frozen model — top {len(sub)} features by importance")


# ---------------------------------------------------------------------------
# Temporal structure of one sample
# ---------------------------------------------------------------------------
def sample_temporal_figure(feature_table: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Mean / std / delta values of one sample for its largest-magnitude features."""
    sub = feature_table.reindex(
        feature_table["mean"].abs().sort_values(ascending=False).index
    ).head(top_n).iloc[::-1]

    fig = go.Figure()
    for col, color in (("mean", COLOR_BLUE), ("std", COLOR_MUTED),
                       ("delta", COLOR_TEAL)):
        fig.add_trace(go.Bar(
            x=sub[col], y=sub["base_feature"], orientation="h",
            name=col, marker_color=color,
            hovertemplate="%{y}<br>" + col + " = %{x:.4f}<extra></extra>",
        ))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.1, x=0))
    fig.update_xaxes(title="Feature value (standardised units as stored)")
    fig.update_yaxes(title="", automargin=True)
    return _style(fig, height=max(340, 30 * len(sub) + 120),
                  title=f"Selected sample — mean / std / delta for its "
                        f"{len(sub)} largest-magnitude base features")
