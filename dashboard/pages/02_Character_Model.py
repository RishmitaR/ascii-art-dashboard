"""Category-2 character-only XGBoost: features, fingerprints, curve, mistakes, per-class."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import (  # noqa: E402
    SEED,
    analysis_metrics,
    analysis_per_group,
    cat2_to_cat1,
    character_fingerprints,
    character_gallery_mistakes,
    character_importance,
    character_train_val_curve,
    character_vocab,
    load_render,
)
from theme import (  # noqa: E402
    MUTED,
    PHOSPHOR,
    WARN,
    apply_theme,
    banner,
    style_fig,
    terminal_note,
    what_this_means,
)

st.set_page_config(page_title="Character Model", layout="wide")
apply_theme()
banner("CHARACTERS")
st.markdown("### Category-2 character-only XGBoost")

metrics = analysis_metrics().set_index("model")
char_row = metrics.loc["character_only"]
terminal_note(
    "This page is the <b>Category-2 character-only</b> model: XGBoost on character "
    "frequencies and structural counts from the ASCII string — no ResNet embeddings. "
    "Fit uses the Eval Category-2 fit split <b>plus ASCIITune</b> (~2.9k weak-label "
    "rows); validation and the locked test stay Eval-only. Locked test: "
    f"accuracy <b>{float(char_row['accuracy']):.3f}</b>, macro-F1 "
    f"<b>{float(char_row['macro_f1']):.3f}</b>. Combined character+picture models live "
    "on the Combined Model page; Category-1 character scores are in the Appendix."
)
st.markdown(
    "Vocabulary is fit on **Eval fit + ASCIITune drawings only** "
    f"({len(character_vocab())} characters). Each drawing becomes relative frequency "
    "columns for those characters, plus 13 structural fields: space share, raw stroke "
    r"counts (`| - _ / \ ( )`), line count, longest line, aspect, ink "
    "density, and character count. That is the whole input — no pixels."
)

vocab = character_vocab()
st.markdown(f"**Vocabulary size:** {len(vocab)} characters")
st.code(
    "".join(ch if ch.isprintable() and ch not in "\t\n\r" else "·" for ch in vocab),
    language=None,
)
st.caption(
    f"Full feature width: {len(vocab)} frequency columns + 13 structural fields = "
    f"{len(vocab) + 13} columns."
)

# ---------------------------------------------------------------------------
# Top features
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Top features")
terminal_note(
    "Frozen Category-2 hyperparameters: <code>max_depth=8</code>, 88 trees, "
    "<code>learning_rate=0.1</code>, <code>colsample_bytree=0.5</code>, early stopping "
    "on validation. Bars are feature importances over the character frequency block "
    "plus structural counts."
)
imp = character_importance().sort_values("importance", ascending=True)
fig_imp = px.bar(
    imp,
    x="importance",
    y="feature",
    orientation="h",
    title="Top 15 features, Category-2 character-only XGBoost",
    color_discrete_sequence=["#33ff66"],
)
style_fig(fig_imp)
fig_imp.update_layout(height=480)
st.plotly_chart(fig_imp, use_container_width=True)
what_this_means(
    "On the ASCIITune 23-group fit the highest bars are digit and letter frequencies "
    "(<code>freq_2</code>, <code>freq_Q</code>, <code>freq_5</code>, <code>freq_8</code>), "
    "then <code>?</code> and <code>]</code> (<code>freq_u003F</code>, <code>freq_u005D</code>). "
    "<code>n_chars</code> and <code>n_lines</code> also sit in the top 15. The stroke "
    "counters do not. Those frequency columns are proxies for drawing style and subject "
    "text inside the ASCII string — not a picture of the ink."
)
st.markdown(
    """
The strongest features are digit, letter, and punctuation frequencies,
plus character count and line count. The stroke counters (`| - _ / \\ ( )`) do not
make the top 15. We think this means that the model is leaning on which characters appear in the string
and letters drawn into the art more than on a silhouette of pipes and dashes.
"""
)

# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Character fingerprints by group")
what_this_means(
    "A <b>fingerprint</b> is the average structural profile of every drawing in a "
    "Category-2 group. Each cell is the mean over drawings in that row. Similar rows "
    "mean groups built from a similar mix of strokes and empty space.<br><br>"
    "<b>space_share</b> — spaces ÷ all characters (how blank the canvas is).<br>"
    "<b>ink</b> — non-space cells ÷ (lines × longest line) (how filled the box is).<br>"
    "<b>pipe</b> <code>|</code>, <b>hyphen</b> <code>-</code>, <b>underscore</b> "
    "<code>_</code>, <b>slash</b> <code>/</code>, <b>backslash</b> <code>\\</code>, "
    "<b>lparen</b> <code>(</code>, <b>rparen</b> <code>)</code> — each character’s "
    "count ÷ string length (verticals, dashes, baselines, diagonals, curves).<br><br>"
    "This heatmap is a description of the drawings. It is separate from the importance "
    "bars above, which also use letter and digit frequencies."
)
fp = character_fingerprints().set_index("category-2")
cols = [
    "space_share",
    "ink",
    "pipe",
    "hyphen",
    "underscore",
    "slash",
    "backslash",
    "lparen",
    "rparen",
]
# Per-column min–max so stroke shares are not washed out by space/ink magnitude.
fp_scaled = fp[cols].copy()
for col in cols:
    lo, hi = float(fp_scaled[col].min()), float(fp_scaled[col].max())
    fp_scaled[col] = 0.0 if hi <= lo else (fp_scaled[col] - lo) / (hi - lo)
fig_fp = px.imshow(
    fp_scaled,
    color_continuous_scale=[[0, "#000000"], [0.5, "#1a8f3a"], [1, "#33ff66"]],
    aspect="auto",
    title="Structural fingerprints by category-2 (column-scaled)",
)
style_fig(fig_fp)
fig_fp.update_layout(height=620)
st.plotly_chart(fig_fp, use_container_width=True)
st.caption(
    "Each column is scaled to its own min–max across groups. A bright cell means that "
    "group is high on that feature relative to the other groups — not an absolute share."
)

# Cluster view of the same fingerprints
parent = cat2_to_cat1()
X = StandardScaler().fit_transform(fp[cols].to_numpy(dtype=np.float64))
coords = PCA(n_components=2, random_state=SEED).fit_transform(X)
cluster_id = AgglomerativeClustering(n_clusters=5).fit_predict(X)
cluster_map = pd.DataFrame(
    {
        "group": fp.index.to_numpy(),
        "pc1": coords[:, 0],
        "pc2": coords[:, 1],
        "cluster": [f"cluster {int(c) + 1}" for c in cluster_id],
        "category-1": [parent.get(str(g), "?") for g in fp.index],
    }
)
fig_cl = px.scatter(
    cluster_map,
    x="pc1",
    y="pc2",
    color="cluster",
    text="group",
    hover_data=["category-1"],
    title="Fingerprint clusters (PCA of structural means)",
)
fig_cl.update_traces(textposition="top center", marker=dict(size=12))
style_fig(fig_cl)
fig_cl.update_layout(height=520)
st.plotly_chart(fig_cl, use_container_width=True)
st.caption(
    "Each point is one Category-2 group. Axes are the first two principal components of "
    "the nine structural means. Color is a 5-way hierarchical clustering on those same "
    "features — groups that sit near each other look alike to the character model."
)
st.markdown(
    """

- **People-shaped ink** clusters together: `activity`, `animal`, `body`, `occupation`,
  `people`, and `role` share dense, figure-like stroke mixes. Easy to confuse on
  characters alone — especially `animal` vs `role` / `people`.
- **Boxy / object-like** groups (`clothing`, `food`, `object`, `transportation`) sit
  near each other: more dashes and fills, less face-like parentheses.
- **Scene / furniture** groups (`building`, `electronics`, `furniture`, `instrument`,
  `place`) form another neighborhood — lots of pipes and frame-like structure. That
  matches high-confidence mistakes that swap `place` ↔ `furniture` / `building`.
- **Sparse / decorative** groups (`character`, `event`, `logo`, `monument`, `nature`,
  `plant`, `sports`) share emptier canvases and lighter stroke rates.
- **`astrology`** is an outlier: its stroke mix does not look like anything else.
"""
)

# ---------------------------------------------------------------------------
# Train vs validation
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Train vs validation (boosting rounds)")
curve = character_train_val_curve()
best_i = int(curve["val_loss"].idxmin())
best_round = int(curve.loc[best_i, "round"])
best_val = float(curve.loc[best_i, "val_loss"])
train_at_best = float(curve.loc[best_i, "train_loss"])
fig_c = go.Figure()
fig_c.add_trace(
    go.Scatter(
        x=curve["round"],
        y=curve["train_loss"],
        mode="lines",
        name="train log-loss",
        line=dict(color=MUTED),
    )
)
fig_c.add_trace(
    go.Scatter(
        x=curve["round"],
        y=curve["val_loss"],
        mode="lines",
        name="val log-loss",
        line=dict(color=PHOSPHOR),
    )
)
fig_c.add_vline(
    x=best_round,
    line_dash="dot",
    line_color=WARN,
    annotation_text=f"best val · round {best_round}",
)
style_fig(fig_c)
fig_c.update_layout(
    height=400,
    title="Category-2 character-only · train vs validation log-loss",
    xaxis_title="boosting round",
    yaxis_title="mlogloss",
)
st.plotly_chart(fig_c, use_container_width=True)
st.caption(
    f"Best validation log-loss {best_val:.3f} at round {best_round} "
    f"(train log-loss {train_at_best:.3f} at the same round). "
    "The locked 697-drawing test set was scored once after early stopping — not every round."
)
st.markdown(
    f"""
The model is overfitting and underfitting at once. By round {best_round}, train
log-loss is down near **{train_at_best:.2f}** while validation is still around
**{best_val:.2f}**. That large gap is classic **overfitting**: the trees are memorizing
quirks of the fit rows (including noisy ASCIITune labels) that do not fully transfer to
held-out Eval drawings.

It is also **underfitting** the real 23-way problem. Macro-F1 on the locked test is only
about **{float(char_row['macro_f1']):.2f}**, and several groups score zero. Character
counts alone do not carry enough geometry to separate every neighbor in the fingerprint
map — so even a model that fits train tightly still cannot learn the hard class
boundaries.
"""
)

# ---------------------------------------------------------------------------
# High-confidence mistakes
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### High-confidence mistakes")
gal = character_gallery_mistakes()
cols_g = st.columns(min(4, max(1, len(gal))))
for col, (_, r) in zip(cols_g, gal.iterrows()):
    im = load_render(int(r["id"]))
    with col:
        if im is not None:
            st.image(im, use_container_width=True)
        st.caption(
            f"#{int(r['id'])} · true={r['true_name']} · pred={r['pred_name']} · "
            f"p={float(r['confidence']):.0%}"
        )
st.markdown(
    """
The highest-confidence mistakes look totally understandable once you look
at the drawings: a `place` that reads like `furniture` or `building`, an `object` that
looks like a `building`, and a sky full of stars (?) scene that could pass for an nebelous generic `object`. 

That pattern is a symptom of **overly broad data labeling**. Category-2 groups lump
many subjects that share the same stroke vocabulary into one bucket while also putting
visually similar art into different buckets. 
"""
)

# ---------------------------------------------------------------------------
# Per-class (bottom)
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Per-class F1 / recall / support")
per = analysis_per_group()
rows = per[per["model"] == "character_only"].sort_values(
    ["support", "name"], ascending=[False, True]
)
st.dataframe(
    rows[["name", "precision", "recall", "f1", "correct", "support"]].round(3),
    use_container_width=True,
    hide_index=True,
)
st.caption(
    "Precision, recall, F1, and support for each class are defined on the "
    "Performance Metrics page."
)
st.page_link("pages/05_Performance_Metrics.py", label="Open Performance Metrics →")

best = (
    per[per["model"] == "character_only"]
    .sort_values(["f1", "support"], ascending=[False, False])
    .head(5)
)
best_bits = ", ".join(
    f"**{r['name']}** (F1 {float(r['f1']):.2f}, support {int(r['support'])})"
    for _, r in best.iterrows()
)
st.markdown(
    f"""
 The strongest scores are {best_bits}.
`transportation`, `animal`, and `building` are the practical wins: enough test support
to be meaningful, and stroke recipes that stand out from the crowd. `astrology` tops
the F1 column but only has two test drawings, so that was essentiall a coin flip.
Thin groups (`logo`, `monument`, `place`, `people`) sit at or near zero which means that there were not
enough distinct character signals once the broad labels collided.
"""
)

st.markdown("---")
st.markdown("#### When to trust character-only over the picture network")
st.markdown(
    """
In theory the character-only model would be prefered when the drawing is short, symbolic, or
mostly punctuation — logos, astrology glyphs, smileys, and other pieces where the
*characters themselves* are the content and a 224px render just looks like sparse dots.
It would also be preferabl to use the character-only model when you care about cheap, stable features that do not depend on
render settings (letterbox, ink thickness, resolution).

The picture network would be prefered when the subject is long, layout-heavy art — animals,
buildings, scenes — where the silhouette and spatial arrangement matter more than which
letters appear. The tuned ResNet is the stronger overall model; character-only remains the better first guess for thin, text-like
drawings and a useful baseline when we want to know what the string alone can carry. 
This will be further explored on the Comparative Analysis page.
"""
)
