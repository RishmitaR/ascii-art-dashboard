"""Category-2 comparative analysis: main models, drawing length, confidence."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import (  # noqa: E402
    analysis_metrics,
    analysis_per_group,
    classes,
    drawings,
    predictions,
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
    your_analysis,
)

MAIN_MODELS = [
    "character_only",
    "small_cnn",
    "resnet_layer2_tune",
    "combined_tune",
]
BASELINE_MODELS = ["uniform_random", "majority_fit"]
OVERALL_MODELS = MAIN_MODELS + BASELINE_MODELS

st.set_page_config(page_title="Comparative Analysis", layout="wide")
apply_theme()
banner("COMPARE")
st.markdown("### Comparative analysis on the Category-2 test set")

terminal_note(
    "Headline comparison uses <b>macro-F1</b> across the four main models "
    "(character, scratch CNN, ResNet tune, combined tune) plus the two baselines. "
    "Accuracy flatters the majority class (animal). Drawing length and confidence "
    "follow below. Base vs ASCIITune and Category-1 family errors live in the Appendix."
)
what_this_means(
    "Every bar uses the same locked 697-drawing Category-2 test set. "
    "Macro-F1 averages 23 class F1s equally. We're looking for models that lift rare groups "
    "without only riding animal accuracy."
)


metrics = analysis_metrics().copy()
metrics = metrics[metrics["model"].isin(OVERALL_MODELS)].sort_values(
    "macro_f1", ascending=True
)

fig = go.Figure()
for col, name in [
    ("accuracy", "accuracy"),
    ("macro_precision", "macro precision"),
    ("macro_recall", "macro recall"),
    ("macro_f1", "macro-F1"),
]:
    fig.add_trace(
        go.Bar(
            y=metrics["model"],
            x=metrics[col],
            name=name,
            orientation="h",
        )
    )
style_fig(fig)
fig.update_layout(
    barmode="group",
    height=420,
    title="Overall metrics (main models + baselines)",
    xaxis_title="score",
)
st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    metrics[
        [
            "model",
            "run",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "groups_with_zero_correct",
        ]
    ].sort_values("macro_f1", ascending=False),
    use_container_width=True,
    hide_index=True,
)

st.markdown("---")
st.markdown("#### Per-class F1 heatmap")
what_this_means(
    "Each cell is one group's F1 under one model. Dark rows are classes nobody got. "
    "Comparing ResNet vs combined the fusion hurt rare groups."
)
per = analysis_per_group()
main_models = [m for m in MAIN_MODELS if m in set(per["model"])]
pivot = (
    per[per["model"].isin(main_models)]
    .pivot(index="name", columns="model", values="f1")
    .reindex(columns=main_models)
)
pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
fig_h = px.imshow(
    pivot,
    color_continuous_scale=[[0, "#000000"], [0.5, "#1a8f3a"], [1, "#33ff66"]],
    aspect="auto",
    title="Per-class F1 across main models",
)
style_fig(fig_h)
fig_h.update_layout(height=640, coloraxis_colorbar=dict(title="F1"))
st.plotly_chart(fig_h, use_container_width=True)

st.markdown("---")
st.markdown("#### Confusion matrix")
class_list = classes()
avail = [m for m in MAIN_MODELS if m in set(per["model"])]
cm_model = st.selectbox(
    "Confusion model",
    avail,
    index=avail.index("resnet_layer2_tune") if "resnet_layer2_tune" in avail else 0,
)
preds = predictions(cm_model)
cm = confusion_matrix(preds["true_name"], preds["pred_name"], labels=class_list)
fig_cm = px.imshow(
    cm,
    x=class_list,
    y=class_list,
    color_continuous_scale=[[0, "#000000"], [0.4, "#1a8f3a"], [1, "#33ff66"]],
    aspect="auto",
    title=f"Confusion · {cm_model}",
    labels=dict(x="predicted", y="true", color="count"),
)
style_fig(fig_cm)
fig_cm.update_layout(height=700)
st.plotly_chart(fig_cm, use_container_width=True)

aliases = {
    "resnet_layer2_tune": "confusion_resnet_layer2_tune.png",
    "combined_tune": "confusion_combined_tune.png",
}
if aliases.get(cm_model) in zip_names():
    with st.expander("Published PNG from analysis export"):
        st.image(zip_png_bytes(aliases[cm_model]))

st.caption(
    "Base vs ASCIITune deltas and Category-1 (seven-class) scores are in the Appendix"
)
st.page_link("pages/10_Appendix.py", label="Open Appendix →")

# ---------------------------------------------------------------------------
# Drawing length
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Drawing length")
terminal_note(
    "ASCIIEval's claim: short drawings favor reading characters; long drawings favor "
    "the picture. These bins use the locked 697-drawing Category-2 test set."
)

arts = drawings()[["id", "n_lines", "category-1", "category-2"]]
length_models = [
    "character_only",
    "small_cnn",
    "combined_from_char",
    "resnet_layer2_tune",
]
bins = [0, 5, 10, 20, 40, 10_000]
bin_labels = ["1–5", "6–10", "11–20", "21–40", "41+"]

rows = []
for m in length_models:
    pred = predictions(m).merge(arts, on="id", how="left")
    pred["bin"] = pd.cut(pred["n_lines"], bins=bins, labels=bin_labels, right=True)
    for b, g in pred.groupby("bin", observed=False):
        rows.append(
            {
                "model": m,
                "lines": b,
                "accuracy": float(g["correct"].mean()) if len(g) else np.nan,
                "n": len(g),
            }
        )
length_df = pd.DataFrame(rows)
fig_l = px.line(
    length_df,
    x="lines",
    y="accuracy",
    color="model",
    markers=True,
    hover_data=["n"],
    title="Accuracy by line-count bin",
    category_orders={"lines": bin_labels},
)
style_fig(fig_l)
fig_l.update_layout(height=420, yaxis_title="accuracy", xaxis_title="lines in drawing")
st.plotly_chart(fig_l, use_container_width=True)
st.caption(
    "ASCIIEval finds short drawings favor text and long drawings favor pictures. "
    "Our analysis shows that to never be the case and that the character-only model"
    " accuracy drop off was incredibly steep after 5 lines."
)


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Confidence")
what_this_means(
    "The left chart sorts guesses by how sure the model was. Green bars are drawings "
    "it got right. Red bars are drawings it got wrong. Bars farther right are guesses "
    "it was more sure about."
    "<br><br>"
    "The right chart shows the reliability curve."
    " A reliability curve over the diagonal means the model is overconfident."
)
conf_model = st.selectbox(
    "Model for confidence plots",
    MAIN_MODELS,
    index=MAIN_MODELS.index("resnet_layer2_tune"),
)
pred = predictions(conf_model).copy()
pred["outcome"] = np.where(pred["correct"], "correct", "wrong")

c1, c2 = st.columns(2)
with c1:
    fig_conf = px.histogram(
        pred,
        x="confidence",
        color="outcome",
        nbins=20,
        barmode="overlay",
        opacity=0.7,
        color_discrete_map={"correct": PHOSPHOR, "wrong": ERR},
        title=f"{conf_model}: confidence by outcome",
    )
    style_fig(fig_conf)
    fig_conf.update_layout(height=400)
    st.plotly_chart(fig_conf, use_container_width=True)

with c2:
    edges = np.linspace(0, 1, 11)
    pred["cbin"] = pd.cut(pred["confidence"], bins=edges, include_lowest=True)
    rel = (
        pred.groupby("cbin", observed=False)
        .agg(confidence=("confidence", "mean"), accuracy=("correct", "mean"), n=("correct", "size"))
        .dropna(subset=["confidence"])
    )
    fig_r = go.Figure()
    fig_r.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="perfect",
            line=dict(color=MUTED, dash="dash"),
        )
    )
    fig_r.add_trace(
        go.Scatter(
            x=rel["confidence"],
            y=rel["accuracy"],
            mode="lines+markers",
            name="model",
            text=rel["n"].astype(str),
            hovertemplate="conf=%{x:.2f}<br>acc=%{y:.2f}<br>n=%{text}<extra></extra>",
            line=dict(color=PHOSPHOR),
        )
    )
    style_fig(fig_r)
    fig_r.update_layout(
        title=f"{conf_model}: reliability curve",
        height=400,
        xaxis_title="mean confidence in bin",
        yaxis_title="accuracy in bin",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
    )
    st.plotly_chart(fig_r, use_container_width=True)
