"""Category-2 combined XGBoost under ASCIITune: character features + ResNet embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import (  # noqa: E402
    analysis_metrics,
    analysis_per_group,
    load_render,
    zip_csv,
    zip_names,
    zip_png_bytes,
)
from theme import (  # noqa: E402
    ERR,
    MUTED,
    PHOSPHOR,
    apply_theme,
    banner,
    style_fig,
    terminal_note,
    what_this_means,
)

# ASCIITune-regime comparison on the locked Category-2 test set
COMPARE_MODELS = [
    ("character_only", "Character-only"),
    ("resnet_layer2_tune", "ResNet"),
    ("combined_tune", "Combined"),
]


def _gallery_mistakes(model_key: str) -> pd.DataFrame:
    fname = f"gallery_mistakes_{model_key}.csv"
    if fname in zip_names():
        return zip_csv(fname)
    return pd.DataFrame(columns=["id", "true_name", "pred_name", "confidence"])


def _show_mistake_gallery(frame: pd.DataFrame, n: int = 4) -> None:
    frame = frame.head(n)
    if len(frame) == 0:
        st.caption("No high-confidence mistakes in the export.")
        return
    cols = st.columns(min(4, max(1, len(frame))))
    for col, (_, r) in zip(cols, frame.iterrows()):
        im = load_render(int(r["id"]))
        with col:
            if im is not None:
                st.image(im, use_container_width=True)
            st.caption(
                f"#{int(r['id'])} · true={r['true_name']} · pred={r['pred_name']} · "
                f"p={float(r['confidence']):.0%}"
            )


st.set_page_config(page_title="Combined Model", layout="wide")
apply_theme()
banner("COMBINED")
st.markdown("### Category-2 combined · ASCIITune")

metrics = analysis_metrics().set_index("model")
tune_row = metrics.loc["combined_tune"]
resnet_tune = metrics.loc["resnet_layer2_tune"]
terminal_note(
    "This page is the <b>Category-2 combined</b> model under the "
    "<b>ASCIITune</b> fit: XGBoost on character frequencies and structural "
    "counts <b>joined</b> to 512 ResNet layer2 embeddings. It concatenates "
    "the two inputs — it does not average two guesses. Same tree settings as "
    "the character page: <code>max_depth=8</code>, 88 trees, "
    "<code>learning_rate=0.1</code>, <code>colsample_bytree=0.5</code>, early "
    "stopping on validation. Locked test "
    f"(<code>combined_tune</code>): accuracy "
    f"<b>{float(tune_row['accuracy']):.3f}</b>, macro-F1 "
    f"<b>{float(tune_row['macro_f1']):.3f}</b> · "
    f"<b>{int(tune_row['groups_with_zero_correct'])}</b> groups with zero "
    "correct. Matching ASCIITune ResNet: accuracy "
    f"<b>{float(resnet_tune['accuracy']):.3f}</b>, macro-F1 "
    f"<b>{float(resnet_tune['macro_f1']):.3f}</b>."
)
what_this_means(
    "Character columns match the character-only page. The picture half is the "
    "512-d penultimate ResNet vector. Fit adds ~2.9k weakly labeled ASCIITune "
    "rows; the locked 697-drawing Category-2 test is fixed. Compare fusion to "
    "the ASCIITune ResNet and the character-only head on that same test set."
)

# ---------------------------------------------------------------------------
# ASCIITune locked-test comparison
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Locked test")
what_this_means(
    "Bars are locked-test <b>accuracy</b> and <b>macro-F1</b> for character-only, "
    "ASCIITune ResNet, and the combined XGBoost — all under the ASCIITune fit."
)

compare_keys = [k for k, _ in COMPARE_MODELS if k in metrics.index]
label_map = dict(COMPARE_MODELS)
rows = []
for key in compare_keys:
    r = metrics.loc[key]
    label = label_map[key]
    rows.append({"model": label, "metric": "accuracy", "value": float(r["accuracy"])})
    rows.append({"model": label, "metric": "macro-F1", "value": float(r["macro_f1"])})
cmp_df = pd.DataFrame(rows)
order = [label_map[k] for k in compare_keys]
fig_b = px.bar(
    cmp_df,
    x="model",
    y="value",
    color="metric",
    barmode="group",
    category_orders={"model": order},
    color_discrete_map={"accuracy": MUTED, "macro-F1": PHOSPHOR},
    title="Locked test · character, ResNet, and combined (ASCIITune fit)",
)
style_fig(fig_b)
fig_b.update_layout(height=420, xaxis_title="", yaxis_title="score")
st.plotly_chart(fig_b, use_container_width=True)
st.caption(
    f"Combined accuracy {float(tune_row['accuracy']):.3f} / "
    f"macro-F1 {float(tune_row['macro_f1']):.3f} vs ResNet "
    f"{float(resnet_tune['accuracy']):.3f} / {float(resnet_tune['macro_f1']):.3f}."
)

st.markdown(
    f"""
The ResNet modelis the stronger head: ResNet
accuracy **{float(resnet_tune['accuracy']):.3f}** and macro-F1
**{float(resnet_tune['macro_f1']):.3f}** beat combined
(**{float(tune_row['accuracy']):.3f}** / **{float(tune_row['macro_f1']):.3f}**),
which leaves **{int(tune_row['groups_with_zero_correct'])}** groups with zero
correct. Weak Tune labels helped the ResNet but did not help the combined model.
"""
)

# ---------------------------------------------------------------------------
# Per-class (ASCIITune combined)
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Per-class F1 / recall / support · `combined_tune`")
per = analysis_per_group()
rows_pg = per[per["model"] == "combined_tune"].sort_values(
    ["support", "name"], ascending=[False, True]
)
st.dataframe(
    rows_pg[["name", "precision", "recall", "f1", "correct", "support"]].round(3),
    use_container_width=True,
    hide_index=True,
)
st.caption(
    "Precision, recall, F1, and support for each class are defined on the "
    "Performance Metrics page."
)
st.page_link("pages/05_Performance_Metrics.py", label="Open Performance Metrics →")

best_tune = (
    per[per["model"] == "combined_tune"]
    .sort_values(["f1", "support"], ascending=[False, False])
    .head(5)
)
tune_bits = ", ".join(
    f"**{r['name']}** (F1 {float(r['f1']):.2f}, support {int(r['support'])})"
    for _, r in best_tune.iterrows()
)
zero_tune = per[(per["model"] == "combined_tune") & (per["correct"] == 0)][
    "name"
].tolist()

# Side-by-side with Tune ResNet on the same classes
resnet_pg = (
    per[per["model"] == "resnet_layer2_tune"][["name", "f1", "correct", "support"]]
    .rename(columns={"f1": "resnet_f1", "correct": "resnet_correct"})
)
comb_pg = rows_pg[["name", "f1", "correct", "support"]].rename(
    columns={"f1": "combined_f1", "correct": "combined_correct"}
)
side = comb_pg.merge(resnet_pg.drop(columns=["support"]), on="name", how="left")
side["delta_f1"] = side["combined_f1"] - side["resnet_f1"]
fig_side = px.bar(
    side.sort_values("delta_f1"),
    x="delta_f1",
    y="name",
    orientation="h",
    color_discrete_sequence=[ERR],
    title="Per-class F1 delta · combined − ResNet (ASCIITune)",
    hover_data=["support", "combined_f1", "resnet_f1"],
)
style_fig(fig_side)
fig_side.update_layout(height=620)
st.plotly_chart(fig_side, use_container_width=True)

st.markdown(
    f"""
rare groups disappear. The F1-delta chart shows where fusion sits below the
ASCIITune ResNet on the same locked test. All classes fell in the f1 metric except except 
for activity and place which were 0 to begin with.
"""
)

# ---------------------------------------------------------------------------
# High-confidence mistakes (ASCIITune only)
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### High-confidence mistakes · `combined_tune`")
what_this_means(
    "Locked-test drawings the combined head was sure about and still got "
    "wrong. Many true labels are swapped for <code>animal</code>"
)
_show_mistake_gallery(_gallery_mistakes("combined_tune"))
if "confusion_combined_tune.png" in zip_names():
    with st.expander("Confusion PNG · combined_tune"):
        st.image(zip_png_bytes("confusion_combined_tune.png"))

st.markdown(
    """
 Confident mistakes sit on top of a head that over-predicts
`animal`. Neighbor swaps still happen (`nature` / `furniture` /
`electronics` → `animal`), but the broader failure is class collapse: rare
groups never get a vote. 
"""
)

# ---------------------------------------------------------------------------
# Closing
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Does fusion help?")
st.markdown(
    """
    No, fusion does not help. It was surprising that we reache the same conclusion as the ASCIIEval
    benchmark, even when using different architecture than a multimodal MLLM. 
"""
)
