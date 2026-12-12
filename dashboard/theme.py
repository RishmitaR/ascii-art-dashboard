"""Terminal phosphor theme and ASCII page banners."""

from __future__ import annotations

import streamlit as st
from pyfiglet import Figlet

PHOSPHOR = "#33ff66"  # banners only
TEXT = "#d3d7cf"  # rgb(211, 215, 207) — body / UI text
DIM = "#3a3b38"
BG = "#000000"
PANEL = "#0a0a0a"
MUTED = "#d3d7cf"
ACCENT = "#d3d7cf"
ERR = "#ff5555"
WARN = "#ffcc00"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=dict(family="DejaVu Sans Mono, monospace", color=TEXT, size=12),
    # Use title.font (not bare title_font) so Plotly does not leave title.text as JS undefined
    title=dict(font=dict(family="DejaVu Sans Mono, monospace", color=TEXT, size=14)),
    legend=dict(bgcolor=PANEL, bordercolor=DIM, font=dict(color=TEXT)),
    xaxis=dict(
        gridcolor="#1a1a1a",
        zerolinecolor=DIM,
        linecolor=DIM,
        tickfont=dict(color=TEXT),
        title_font=dict(color=TEXT),
    ),
    yaxis=dict(
        gridcolor="#1a1a1a",
        zerolinecolor=DIM,
        linecolor=DIM,
        tickfont=dict(color=TEXT),
        title_font=dict(color=TEXT),
    ),
    colorway=[PHOSPHOR, "#66ff99", "#99ffcc", WARN, "#44cc88", "#88aa88", "#22aa55"],
    margin=dict(l=50, r=20, t=50, b=50),
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap');

html, body, [class*="css"] {{
  font-family: "DejaVu Sans Mono", "Share Tech Mono", "Courier New", monospace !important;
}}

.stApp {{
  background-color: {BG};
  color: {TEXT};
}}

section[data-testid="stSidebar"] {{
  background-color: {PANEL};
  border-right: 1px solid {DIM};
}}

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] * {{
  color: {PHOSPHOR} !important;
}}

/* Main-pane copy (not sidebar, not banners) */
.stApp .block-container h1,
.stApp .block-container h2,
.stApp .block-container h3,
.stApp .block-container h4,
.stApp .block-container h5,
.stApp .block-container h6,
.stApp .block-container p,
.stApp .block-container label,
.stApp .block-container li,
.stApp .block-container div[data-testid="stMarkdownContainer"],
.stApp .block-container div[data-testid="stMarkdownContainer"] p,
.stApp .block-container div[data-testid="stMarkdownContainer"] span {{
  color: {TEXT} !important;
}}

/* Hyperlinks — phosphor green */
.stApp .block-container a,
.stApp .block-container a:link,
.stApp .block-container a:visited,
.stApp .block-container a:hover,
.stApp .block-container a:active,
.stApp .block-container div[data-testid="stMarkdownContainer"] a,
.stApp .block-container div[data-testid="stMarkdownContainer"] a span {{
  color: {PHOSPHOR} !important;
  text-decoration: underline;
}}

/* ASCII banners via st.code — phosphor mono (beats body text rules) */
div[data-testid="stCode"],
div[data-testid="stCode"] *,
.stApp .block-container div[data-testid="stCode"],
.stApp .block-container div[data-testid="stCode"] *,
.stApp .block-container div[data-testid="stCode"] span,
.stApp .block-container div[data-testid="stCode"] code,
.stApp .block-container div[data-testid="stCode"] pre {{
  color: {PHOSPHOR} !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}}

div[data-testid="stCode"] {{
  border-radius: 0 !important;
  padding: 0 !important;
  overflow-x: auto !important;
}}

div[data-testid="stCode"] pre,
div[data-testid="stCode"] code {{
  font-family: "Share Tech Mono", "DejaVu Sans Mono", "Courier New", Consolas, monospace !important;
  white-space: pre !important;
  word-break: normal !important;
  overflow-wrap: normal !important;
  line-height: 1.2 !important;
  font-size: 13px !important;
  letter-spacing: 0 !important;
}}

/* Optional non-green page banner (keyed container; beats default phosphor) */
.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"],
.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"] *,
.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"] span,
.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"] code,
.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"] pre {{
  color: var(--page-banner-color, {PHOSPHOR}) !important;
}}

div[data-testid="stCode"] button,
div[data-testid="stCode"] [data-testid="stElementToolbar"] {{
  display: none !important;
}}

.terminal-box {{
  border: 1px solid {DIM};
  background: {PANEL};
  padding: 0.9rem 1rem;
  margin: 0.6rem 0 1rem 0;
  color: {TEXT};
}}

.means-box {{
  border-left: 3px solid {PHOSPHOR};
  background: {PANEL};
  padding: 0.85rem 1rem;
  margin: 0.5rem 0 1rem 0;
  color: {TEXT};
}}

.means-box .means-label {{
  color: {PHOSPHOR} !important;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  font-size: 0.75rem;
  margin-bottom: 0.35rem;
}}

.analysis-box {{
  border: 1px dashed {PHOSPHOR};
  background: #061006;
  padding: 0.85rem 1rem;
  margin: 0.75rem 0 1.1rem 0;
  color: {TEXT};
}}

.analysis-box .analysis-label {{
  color: {PHOSPHOR} !important;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  font-size: 0.75rem;
  margin-bottom: 0.35rem;
}}

.muted {{
  color: {TEXT} !important;
}}

.muted a {{
  color: {PHOSPHOR} !important;
  text-decoration: underline;
}}

div[data-testid="stMetricValue"] {{
  color: {TEXT} !important;
  font-family: "DejaVu Sans Mono", monospace !important;
}}

div[data-testid="stMetricLabel"] {{
  color: {TEXT} !important;
}}

hr {{
  border-color: {DIM};
}}

.stSelectbox label, .stRadio label {{
  color: {TEXT} !important;
}}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def banner(text: str, font: str = "sub-zero", *, color: str | None = None) -> None:
    """Page title in the manytools / FIGlet sub-zero style."""
    try:
        art = Figlet(font=font, width=160).renderText(text)
    except Exception:
        art = Figlet(font="slant", width=160).renderText(text)
    raw_banner(art, color=color)


def raw_banner(art: str, *, color: str | None = None) -> None:
    """Render FIGlet / pasted ASCII with Streamlit's code block (true monospace)."""
    body = art.strip("\n")
    ink = color or PHOSPHOR
    if ink.lower() != PHOSPHOR.lower():
        st.markdown(
            f"<style>\n"
            f'.stApp .block-container div[class*="st-key-page_banner"] {{ --page-banner-color: {ink}; }}\n'
            f'.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"],\n'
            f'.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"] *,\n'
            f'.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"] span,\n'
            f'.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"] code,\n'
            f'.stApp .block-container div[class*="st-key-page_banner"] div[data-testid="stCode"] pre {{\n'
            f"  color: {ink} !important;\n"
            f"}}\n"
            f"</style>",
            unsafe_allow_html=True,
        )
        with st.container(key="page_banner", gap=None):
            st.code(body, language=None)
    else:
        st.code(body, language=None)


def terminal_note(text: str) -> None:
    st.markdown(f'<div class="terminal-box">{text}</div>', unsafe_allow_html=True)


def what_this_means(text: str) -> None:
    """Explain how to read the chart / numbers on this section."""
    st.markdown(
        f'<div class="means-box"><div class="means-label">What does this mean</div>{text}</div>',
        unsafe_allow_html=True,
    )


def your_analysis(*prompts: str) -> None:
    """Marked placeholders for the user's own wording (from blog <!-- edit --> spots)."""
    bullets = "".join(f"<li>{p}</li>" for p in prompts) if prompts else "<li>Add your take here.</li>"
    st.markdown(
        '<div class="analysis-box">'
        '<div class="analysis-label">Your analysis — replace this</div>'
        "<p>Write this in your own words. Suggested prompts:</p>"
        f"<ul>{bullets}</ul>"
        "</div>",
        unsafe_allow_html=True,
    )


def style_fig(fig):
    fig.update_layout(**PLOTLY_LAYOUT)
    # Bare title_font / partial title updates can render the literal string "undefined"
    title = fig.layout.title
    if title is None or title.text in (None, "undefined"):
        fig.update_layout(title_text="")
    return fig
