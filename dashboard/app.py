"""ASCIIEval intro (dashboard + blog opening)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from load import (
    MIN_CAT3,
    drawings,
    example_drawing_id,
    load_render,
    taxonomy_counts,
)
from theme import apply_theme, banner, style_fig

st.set_page_config(
    page_title="ASCII Art Exploration",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()
banner("ASCII ART")
st.markdown("### ASCII Art Exploration")

st.markdown(
    """
We've all seen text-based representations of symbols online and have probably used them
in our own communication. From :0 to express surprise to (╯°□°)╯︵ ┻━┻ to express rage.
Ordinary text characters have been used to represent images since the typewriter, and
using keyboard characters to represent images was very prevalent in early computing
systems and early internet culture.

This general art form is typically described as ASCII art, even when the symbols used in
the text-based representation do not necessarily use only the 95 printable characters
that make up the ASCII standard. Generally speaking, ASCII art nowadays is seen mostly as
a cool visual typography, but in the era of LLM dominance ASCII art has a surprising
connection to LLM security.

The research paper [ArtPrompt](https://arxiv.org/abs/2402.11753) from 2024 found that LLM
safety features that read prompts as ordinary text can miss a word that has been redrawn
with ASCII characters. This paper acted sort of like a launching point for researchers to
look more into how LLMs interact with text-based visualizations, which led to the
development of a new LLM benchmark called [ASCIIEval](https://arxiv.org/abs/2410.01733),
and with this benchmark came a Hugging Face dataset of labeled ASCII art.

We thought it would be interesting to explore this dataset using concepts we've learned
in class.

This app is the interactive dashboard for that project, with write-up context on each
page. Sidebar pages walk Data → Character model → Image models → Combined model →
Performance Metrics → Comparative Analysis → Errors → Conclusions, then **Appendix**.
"""
)

d = drawings()
tax = taxonomy_counts()
cat3_all = int(tax["category-3"].nunique())
cat3_counts = tax["category-3"].value_counts()
cat3_kept = int((cat3_counts >= MIN_CAT3).sum())

st.markdown('<div style="height: 1.5rem;"></div>', unsafe_allow_html=True)
st.markdown("#### Data overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Drawings (raw)", "3,526")
c2.metric("After dedup", f"{len(d):,}")
c3.metric("Category-1 classes", tax["category-1"].nunique())
c4.metric("Category-2 groups", tax["category-2"].nunique())
c5.metric(
    "Category-3 names",
    f"{cat3_kept:,}",
    help=f"Names with ≥{MIN_CAT3} drawings after filtering (was {cat3_all:,} before the cutoff).",
)
st.caption(
    f"Category-3 started at **{cat3_all:,}** specific names in the dataset. "
    f"We keep only names with at least **{MIN_CAT3}** drawings so a stratified split is possible — "
    f"**{cat3_kept:,}** names after that cutoff."
)

st.markdown(
    """
**Category-1** is the seven broad classes (for example animals & natural, objects, symbols).
**Category-2** is the middle taxonomy — 23 groups that refine those classes (animal / nature /
plant under animals & natural). **Category-3** is the specific subject name (bird, sword, beer).
Most interactive scores later in this dashboard use the locked **23-way Category-2** test set.
"""
)

st.markdown("---")
st.markdown("#### Data Breakdown")


sun = (
    tax.groupby(["category-1", "category-2"], as_index=False)
    .size()
    .rename(columns={"size": "count"})
)
fig = px.sunburst(
    sun,
    path=["category-1", "category-2"],
    values="count",
    color="category-1",
    color_discrete_sequence=px.colors.qualitative.Set2,
)
fig.update_traces(
    textfont_color="#33ff66",
    root_color="#000000",
    hovertemplate="%{label}<br>%{value} drawings<extra></extra>",
    customdata=None,
)
style_fig(fig)
fig.update_layout(height=520, margin=dict(t=20, l=10, r=10, b=10), showlegend=False)
st.plotly_chart(fig, use_container_width=True)

st.markdown("#### Example drawing")
st.markdown(
    "Here's an aardvark (an Orcyteropus Afer if you want to be scientific about it). "
    "The left is the art rendered as pixels, the right is it rendered as the raw character string."
)
did = example_drawing_id()
row = d.loc[d["id"] == did].iloc[0]
img_col, ascii_col = st.columns([1, 1])
with img_col:
    im = load_render(did)
    if im is not None:
        st.image(im, use_container_width=True)
with ascii_col:
    st.code(str(row["ascii_art"])[:1200], language=None)

st.markdown("#### Project roadmap")
st.markdown(
    """
[ASCIIEval](https://arxiv.org/abs/2410.01733) (Jia et al., 2024) found that when large language
models try to identify ASCII art, they do much worse when they read the characters as text,
and they do better when they see a picture of the drawing. Giving them both at once makes
them worse. Short drawings favored the tex while long drawings favor the picture.

We wanted to conduct our own version of testing this benchmark, but with CNNs and XGBoost
model fittings, by defining a **character-only model**, a **CNN model**, and then a **combined model** that
uses the final-layer output of the CNN as features alongside the character features. The
rest of the dashboard explores the results of the character-only model, the from-scratch
CNN, the fine-tuned ResNet, and the character model plus ResNet CNN features.
The character model and the scratch CNN on those pages were refit with ASCIITune
in the training rows. The locked Category-2 test set does not include those rows.
"""
)

st.markdown("---")
