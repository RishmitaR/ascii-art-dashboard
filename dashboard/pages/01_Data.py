"""Data page: label splits, ASCIITune, character features, and CNN transforms."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import (  # noqa: E402
    CAT1_SPLIT_COUNTS,
    asciitune_adds_by_group,
    asciitune_drop_summary,
    asciitune_mcq_example,
    asciitune_preview,
    category2_split,
    category3_split,
    character_feature_preview,
    character_vocab,
    drawings_preview,
    example_drawing_id,
    transform_demo_images,
)
from theme import apply_theme, banner, style_fig, terminal_note, what_this_means, your_analysis  # noqa: E402

st.set_page_config(page_title="Data", layout="wide")
apply_theme()
banner("DATA")
st.markdown("### How the drawings were split, labeled, and turned into model inputs")

terminal_note(
    "This page is how the drawings were <b>split</b>, <b>labeled</b>, and turned into "
    "model inputs. We started on 7 broad classes, tried 122 specific names, and settled "
    "on the <b>23 Category-2 groups</b> that the rest of the dashboard scores. "
    "ASCIITune adds weakly labeled fit rows; validation and the locked "
    "<b>697-drawing</b> test stay the original Eval drawings. Below that: the character "
    "table the text model trains on, and the 224×224 transforms the picture models see."
)

# ---------------------------------------------------------------------------
# 1. How the labels were split
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("## 1. How the labels were split")
st.markdown(
    """
We initially trained a model on the seven broad classes of the dataset but as we kept trying to 
fit to these seven categories we realized that the categories were so broad that it didn't make sense to keep training on them. 
From there we switched to training on category-3 labels. On the surface it looks like the category-3 label provides 354 labels, but
when we looked deeper we found that there were only 122 unique names in the dataset after
filtering for names with at least 8 drawings. Training on the 122-name classification task
proved difficult because many classes had so little data that the model was unable to
generalize to new drawings of known subjects. The final model we trained was on the 23-group
classification task, and all further comparison of models and analysis of model performance
will be done on that 23-group task. The appendix of the blog post contains more details on the
performance of the 7-class and 122-name classification tasks.
"""
)

tab1, tab2, tab3 = st.tabs(
    ["Category-1 (7 classes)", "Category-3 (122 names)", "Category-2 (23 groups)"]
)

with tab1:
    st.markdown("#### Page-grouped 80/20 split · seed 382")
    terminal_note(
        "Most drawings come from <b>gallery pages</b> (one web page of related art). "
        "We kept each of those pages entirely in train or entirely in test, so the model "
        "could not memorize near-copies from the same page and then see them again on the "
        "test set. One huge source — <b>apehex</b> — mixes every class on a single URL, so "
        "we split those drawings one by one. Train ends up with about <b>2,789</b> drawings "
        "and test with <b>696</b>. Symbols test is only <b>7</b>; food test is only <b>13</b>. "
        "Train food is mostly apples and chocolate; test food is beer and ice cream. "
        "Train symbols include astrology; test symbols are linux, signs, and no smoking."
    )
    what_this_means(
        "The original idea was a very rigorous test: can the model still say “food” when "
        "the test drawings are mugs and ice cream instead of the apples it trained on? "
        "Keeping a whole gallery page together was meant to prevent data leakage just in "
        "case a test image was essentially a copy of something already in train."
    )
    long = CAT1_SPLIT_COUNTS.melt(
        id_vars="class", value_vars=["train", "test"], var_name="split", value_name="count"
    )
    fig = px.bar(
        long,
        x="count",
        y="class",
        color="split",
        orientation="h",
        barmode="stack",
        color_discrete_map={"train": "#33ff66", "test": "#1a8f3a"},
        title="Category-1 train vs test counts",
    )
    style_fig(fig)
    fig.update_layout(height=420, yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        CAT1_SPLIT_COUNTS.assign(total=lambda d: d["train"] + d["test"]),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    st.markdown("#### Stratified Specific split · names with ≥ 8 drawings · seed 382")
    with st.spinner("Recomputing Category-3 split…"):
        manifest, rare = category3_split()
    terminal_note(
        f"We dropped the gallery / apehex page split here. Most specific names live on "
        f"<b>one</b> gallery page — if that page goes entirely to test, the model never "
        f"sees that name in training (and the reverse). So we switched to a stratified "
        f"drawing-level split: every kept name shows up in fit, validation, and test. "
        f"Kept <b>122</b> names ({len(manifest):,} drawings) with at least 8 drawings each; "
        f"excluded <b>{rare}</b> rarer names."
    )
    what_this_means(
        "This asks a softer question than Category-1: can the model recognize a <b>new "
        "drawing of a bird</b> after it has already seen other birds? It does not ask the "
        "model to invent a never-seen subject the way page holdout did for food and "
        "symbols. The tradeoff is thin classes — many names barely clear the floor of 8 — "
        "so the model still struggled to generalize."
    )
    coverage3 = (
        pd.crosstab(manifest["name"], manifest["split"])
        .reindex(columns=["fit", "validation", "test"], fill_value=0)
    )
    coverage3["total"] = coverage3.sum(axis=1)
    top = coverage3.nlargest(40, "total").drop(columns="total").reset_index()
    long3 = top.melt(
        id_vars="name",
        value_vars=["fit", "validation", "test"],
        var_name="split",
        value_name="count",
    )
    fig3 = px.bar(
        long3,
        x="count",
        y="name",
        color="split",
        orientation="h",
        barmode="stack",
        color_discrete_map={
            "fit": "#33ff66",
            "validation": "#66ff99",
            "test": "#1a8f3a",
        },
        title="Category-3 fit / validation / test (40 largest names)",
    )
    style_fig(fig3)
    fig3.update_layout(height=900, yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig3, use_container_width=True)
    totals3 = manifest["split"].value_counts().rename_axis("split").reset_index(name="count")
    st.dataframe(totals3, use_container_width=True, hide_index=True)
    st.caption(
        f"{manifest['name'].nunique()} names · {len(manifest):,} drawings · "
        f"{rare} rare-name drawings excluded"
    )

with tab3:
    st.markdown("#### Stratified fit / validation / test · seed 382")
    terminal_note(
        "We also dropped the gallery / apehex page split for Category-2. The same problem "
        "shows up at this middle label: holding whole pages out can empty a thin group, "
        "and Category-1’s hard subject shift made rare classes nearly impossible. Instead "
        "we use a stratified split on all <b>3,485</b> drawings across <b>23</b> groups: "
        "<b>2,509</b> fit · <b>279</b> validation · <b>697</b> test, so every group appears "
        "on every side. Category-1 scores do <b>not</b> carry over."
    )
    what_this_means(
        "This is the middle ground between seven huge buckets and 122 thin names. Fit "
        "trains, validation picks the checkpoint, and test is scored once. Drawings from "
        "the same gallery can land on both sides, so it is an easier exam than page "
        "holdout — and it is the exam the rest of this dashboard uses."
    )
    split = category2_split()
    coverage = (
        pd.crosstab(split["name"], split["split"])
        .reindex(columns=["fit", "validation", "test"], fill_value=0)
        .reset_index()
    )
    long2 = coverage.melt(
        id_vars="name",
        value_vars=["fit", "validation", "test"],
        var_name="split",
        value_name="count",
    )
    fig2 = px.bar(
        long2,
        x="count",
        y="name",
        color="split",
        orientation="h",
        barmode="stack",
        color_discrete_map={
            "fit": "#33ff66",
            "validation": "#66ff99",
            "test": "#1a8f3a",
        },
        title="Category-2 fit / validation / test by group",
    )
    style_fig(fig2)
    fig2.update_layout(height=700, yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig2, use_container_width=True)
    totals = split["split"].value_counts().rename_axis("split").reset_index(name="count")
    st.dataframe(totals, use_container_width=True, hide_index=True)

st.markdown("#### Processed tables the later pages join on")
terminal_note(
    "Characters, Performance Metrics, Comparative Analysis, and Errors all score the "
    "<b>locked Category-2 test set</b> (697 drawings). The 697 test ids stay fixed. "
)
st.markdown("**Drawings** (first five rows after dedup)")
st.dataframe(drawings_preview(5), use_container_width=True, hide_index=True)
st.markdown("**Category-2 split** (`id`, `name`, `y`, `split`)")
st.dataframe(category2_split().head(5), use_container_width=True, hide_index=True)
st.caption(
    "This `id` / `name` / `y` / `split` frame is the table later pages join on. "
    "Scores from Category-1, Category-2, and Category-3 are not comparable."
)

# ---------------------------------------------------------------------------
# 2. ASCIITune
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("## 2. ASCIITune added to the fit set")
terminal_note(
    "ASCIITune (<code>train.jsonl</code>) is a second Hugging Face file from the same "
    "ASCIIEval project. Unlike Eval, it has <b>no</b> Category-1 / Category-2 / Category-3 "
    "fields. Each row is a drawing plus a <b>four-way multiple-choice</b> question: four "
    "concept words, one marked correct. We brought it in only after Category-2 was the "
    "working label, and only as extra <b>fit</b> rows. Validation and the 697 test "
    "drawings stay the original Eval drawings."
)

st.markdown("#### What a Tune row looks like")
mcq = asciitune_mcq_example()
art_col, choice_col = st.columns([1.4, 1])
with art_col:
    st.markdown("**ASCII drawing**")
    st.code(mcq["ascii_art"], language=None)
with choice_col:
    st.markdown("**Multiple choice** (one label is 1)")
    for choice, label in zip(mcq["choices"], mcq["labels"]):
        mark = "✓ correct" if int(label) == 1 else ""
        st.markdown(f"- `{choice}` {'**' + mark + '**' if mark else ''}")
    st.caption(
        f"Correct concept: **{mcq['concept']}** → mapped Category-2 group "
        f"**{mcq['mapped_category2']}**"
        + (f" · [source page]({mcq['url']})" if mcq.get("url") else "")
    )
what_this_means(
    "The drawing is the same kind of ASCII art as Eval. The “label” we can use is only "
    "that correct MCQ word — not a hand-curated Category-2 field. That is why Tune labels "
    "are called weak."
)

st.markdown("#### What the matching script does")
st.markdown(
    """
`scripts/build_asciitune_category2.py` walks every Tune row and tries to borrow a
Category-2 group from Eval:

1. **Build a concept map from Eval.** For every Eval `category-3` name (e.g. `bathing`,
   `apple`), count which `category-2` group it sits in. That name → group map is the only
   bridge we have.
2. **Read the Tune answer.** Take the choice whose `labels` entry is `1` (above:
   `bathing`).
3. **Exact string match.** Keep the row only if that word appears as an Eval category-3
   name, spelling and all. No fuzzy match, no synonyms (`bathing` ≠ `bath`).
4. **Assign Category-2.** Copy the mapped group (`bathing` → `activity`). If Eval used
   more than one group for the same name (`apple`, `bicycle`, `mouse`, `office building`,
   `watch`), the **majority** group wins.
5. **Dedup.** Drop the row if its `ascii_art` already appears in Eval, or if we already
   kept that string from Tune. Surviving rows get new ids **3485–6349** and
   `source = asciitune`.

Of **11,836** Tune rows, **2,865** survive. The fit set grows from 2,509 Eval drawings to
about **5,374**. The 279 validation and 697 test drawings do not change.
"""
)

st.markdown("#### Why most rows were dropped")
st.dataframe(asciitune_drop_summary(), use_container_width=True, hide_index=True)
terminal_note(
    "The big drop — <b>8,909</b> rows / <b>2,070</b> concepts — is almost all “this MCQ "
    "answer is not an Eval category-3 name.” Many answers are gallery <b>page titles</b> "
    "or meta junk (<code>text</code>, <code>fontset</code>, <code>border</code>, "
    "<code>misc</code>), not subjects like bird or beer. Others are real subjects Eval "
    "never labeled under that exact spelling (<code>penguin</code>, <code>skull</code>, "
    "<code>heart</code>). Without an Eval name we have no Category-2 to assign, so the "
    "script cannot invent one. The smaller drops remove exact string copies so Tune "
    "cannot leak into the locked Eval test set."
)
what_this_means(
    "These labels are weak — the MCQ concept is not the same taxonomy pass as Eval’s "
    "`category-2` field. The Appendix’s with-Tune vs without-Tune comparison is this "
    "same locked Category-2 test set, with and without those 2,865 fit rows. ResNet "
    "improves but the combined character+embedding model does not."
)

adds = asciitune_adds_by_group()
fig_tune = px.bar(
    adds,
    x="new_fit_rows",
    y="name",
    orientation="h",
    title="ASCIITune new fit rows by category-2 group",
    color_discrete_sequence=["#33ff66"],
)
style_fig(fig_tune)
fig_tune.update_layout(height=620)
st.plotly_chart(fig_tune, use_container_width=True)
st.caption(
    "The add is uneven: animal gets 891 of the new rows; character and astrology get none."
)

st.markdown("**ASCIITune fit rows** (first five; ids start at 3485)")
st.dataframe(asciitune_preview(5), use_container_width=True, hide_index=True)
st.caption(
    "Processed fit-only table (`source = asciitune`). These rows never enter the locked test set. "
    "Later dashboard comparisons still score the Category-2 Eval test ids."
)
terminal_note(
    "From here on, <b>all further analysis in this dashboard</b> is for the Category-2 "
    "models trained with ASCIITune folded into the fit set. The locked 697-drawing Eval test set "
    "stays the same either way."
)

# ---------------------------------------------------------------------------
# 3. Character-model table
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("## 3. The character-model table")
vocab = character_vocab()
terminal_note(
    f"One row per drawing. Vocabulary is fit on <b>Eval fit + ASCIITune</b> drawings only "
    f"({len(vocab)} characters). A character that never appears in that fit set has no "
    "column. <code>freq_*</code> is that character’s count divided by the drawing’s "
    "character count — awkward characters use names like <code>freq_u007C</code> for "
    "<code>|</code>. Plus <code>space_share</code>, raw stroke counts "
    "(<code>| - _ / \\ ( )</code>), <code>n_lines</code>, <code>max_line_len</code>, "
    "<code>aspect</code>, <code>ink</code>, and <code>n_chars</code>."
)


did = example_drawing_id()
st.markdown(f"**Example character-feature row** (drawing `#{did}`)")
preview = character_feature_preview(did)
st.dataframe(preview, use_container_width=True, hide_index=True)
st.caption(
    f"Slice of the row the character model trains on: 13 structural fields plus the "
    f"highest frequency columns here. Full width is {len(vocab)} frequency columns "
    f"+ 13 structural fields."
)
st.code(
    "".join(ch if ch.isprintable() and ch not in "\t\n\r" else "·" for ch in vocab),
    language=None,
)
st.caption(f"Category-2 Eval+ASCIITune fit vocabulary ({len(vocab)} characters).")

# ---------------------------------------------------------------------------
# 4. CNN image transforms
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("## 4. CNN image transforms")
terminal_note(
    "Cached 224×224 renders: DejaVu Sans Mono, black on white, cropped tight, padded to a "
    "white square, then <code>BOX</code>-resized. Training then changes those pixels; "
    "validation and test only thicken the ink so the scored image stays sharp."
)
st.markdown(
    """
- **Ink thicken:** `ImageFilter.MinFilter(3)` — a one-pixel dark dilation. Thin strokes
  otherwise disappear after the shrink.
- **Mild Gaussian blur (fit only):** probability 0.5, radius drawn between 0.3 and 0.8.
- **Shift and scale (fit only):** about 8% translation, scale 0.85–1.1, shear ±5°, white
  fill, no rotation and no horizontal flip.
"""
)


demos = transform_demo_images(did)
if demos:
    cols = st.columns(4)
    for col, (label, img) in zip(cols, demos.items()):
        with col:
            st.image(img, caption=label, use_container_width=True)
    st.caption(
        f"Same drawing `#{did}`. Left to right: cached letterbox render → thicken → "
        "thicken + mid-range blur (radius 0.55) → thicken + blur + fixed affine. "
        "Blur and the shift are training-only."
    )
else:
    st.warning(f"No cached 224 render found for drawing #{did}.")
