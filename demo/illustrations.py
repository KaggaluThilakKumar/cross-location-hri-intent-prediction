"""
Inline SVG illustrations for the demonstration.

The figures live as real `.svg` files under ``assets/illustrations/`` and are
inlined into the page rather than referenced by URL. Inlining is deliberate:
Streamlit serves static files only under an opt-in static directory, and an
inlined SVG cannot break when the application is launched from a different
working directory — which matters because the demo must run both from the
development folder and from the submission folder.

Everything is vector and offline. No network request is made, and the whole
set is a few kilobytes.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

ILLUSTRATION_DIR = Path(__file__).resolve().parent / "assets" / "illustrations"

HRI_LOBBY = "hri_lobby.svg"
SKELETON_POSE = "skeleton_pose.svg"
RELATIVE_POSITION = "relative_position.svg"
PIPELINE = "pipeline.svg"


@lru_cache(maxsize=16)
def load_svg(name: str) -> str | None:
    """Return the raw SVG markup, or None when the asset is unavailable.

    Returning None rather than raising keeps a missing decorative asset from
    taking the whole application down; every caller degrades silently.
    """
    path = ILLUSTRATION_DIR / name
    try:
        svg = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if not svg.lstrip().startswith("<svg"):
        return None

    # Flatten to a single line before inlining. Streamlit renders markdown
    # around raw HTML, and markdown treats a line indented by four or more
    # spaces as a code block -- which turns the nested, indented elements of a
    # pretty-printed SVG into visible source text instead of a picture.
    # Collapsing the whitespace removes that failure mode entirely; the files
    # on disk stay readable and diffable.
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)   # drop XML comments
    svg = re.sub(r">\s+<", "><", svg)                  # no gaps between tags
    svg = re.sub(r"\s*\n\s*", " ", svg)                # any remaining newlines
    return svg.strip()


def render(name: str, *, max_width: str = "100%", caption: str | None = None) -> str:
    """HTML for one illustration, ready for ``st.markdown(unsafe_allow_html=True)``.

    Returns an empty string when the asset is missing, so a caller can write
    ``st.markdown(render(...), unsafe_allow_html=True)`` unconditionally.
    """
    svg = load_svg(name)
    if svg is None:
        return ""
    cap = (
        f'<figcaption style="color:#6B7484;font-size:.84rem;line-height:1.4;'
        f'margin-top:.35rem;text-align:center;">{caption}</figcaption>'
        if caption else ""
    )
    return (
        f'<figure style="margin:.2rem auto 1.0rem auto;max-width:{max_width};">'
        f'<div style="width:100%;">{svg}</div>{cap}</figure>'
    )
