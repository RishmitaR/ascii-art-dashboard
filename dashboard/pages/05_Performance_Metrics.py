"""Performance metrics: definitions, baselines, and per-class explainer."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import analysis_metrics, analysis_per_group, load_render, predictions  # noqa: E402
from theme import (  # noqa: E402
    ACCENT,
    apply_theme,
    banner,
    style_fig,
    terminal_note,
    what_this_means,
)

PAGE_MODELS = [
    ("character_only", "Character model"),
    ("small_cnn", "Scratch CNN · ASCIITune"),
    ("resnet_layer2_tune", "ResNet"),
    ("combined_tune", "Combination"),
]
MODEL_LABELS = dict(PAGE_MODELS)
MODEL_KEYS = [k for k, _ in PAGE_MODELS]
IDEAL_F1 = 0.70

st.set_page_config(page_title="Performance Metrics", layout="wide")
apply_theme()
banner("PERFORMANCE METRICS")
st.markdown("### How we score the models")

terminal_note(
    "Throughout this dashboard we've used the following metrics to evaluate "
    "the performance of the models.<br><br>"
    "<b>Accuracy</b> = drawings predicted correctly / 697.<br><br>"
    "<b>Support</b> = test drawings whose true label is that class.<br><br>"
    "<b>Recall</b> (accuracy on that class) = correct predictions of that class / support.<br><br>"
    "<b>Precision</b> = correct predictions of that class / times the model said that class.<br><br>"
    "<b>F1</b> = 2 × precision × recall / (precision + recall). It sits between precision "
    "and recall and is pulled toward the worse one.<br><br>"
    "<b>Macro-F1</b> = the average of the 23 class F1s, so a class with 6 test drawings "
    "counts the same as animal (173)."
)

# ---------------------------------------------------------------------------
# Four models + baselines + 70% bar
# ---------------------------------------------------------------------------
st.markdown("#### Four Category-2 models and the bars they have to clear")

metrics = analysis_metrics().set_index("model")
rows = []
for key, label in PAGE_MODELS:
    r = metrics.loc[key]
    rows.append(
        {
            "model": label,
            "accuracy": float(r["accuracy"]),
            "macro_precision": float(r["macro_precision"]),
            "macro_recall": float(r["macro_recall"]),
            "macro_f1": float(r["macro_f1"]),
            "groups_with_zero_correct": int(r["groups_with_zero_correct"]),
        }
    )
for key, label in [
    ("uniform_random", "Random guess"),
    ("majority_fit", "Always guess majority (animal)"),
]:
    r = metrics.loc[key]
    rows.append(
        {
            "model": label,
            "accuracy": float(r["accuracy"]),
            "macro_precision": float(r["macro_precision"]),
            "macro_recall": float(r["macro_recall"]),
            "macro_f1": float(r["macro_f1"]),
            "groups_with_zero_correct": int(r["groups_with_zero_correct"]),
        }
    )
display = pd.DataFrame(rows)
for col in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
    display[col] = display[col].round(3)
st.dataframe(display, use_container_width=True, hide_index=True)
if "run" in metrics.columns and str(metrics.loc["small_cnn", "run"]) == "asciitune":
    st.caption(
        "Scratch CNN was refit with the Eval training split plus 2,865 ASCIITune rows. "
        "Validation and this locked test set stayed Eval-only. Character, ResNet, and "
        "Combination on this page are the ASCIITune runs as well."
    )

what_this_means(
    "<b>Random guess.</b> Pick one of 23 classes with equal chance. Expected "
    "accuracy is 1/23 ≈ 4.3%. The published one-draw row is accuracy 0.042 and "
    "macro-F1 0.031.<br><br>"
    "<b>Always guess the majority class.</b> Animal is 173/697 of the test set, "
    "so accuracy is 0.248. That class has recall 1 and precision 0.248 "
    "(F1 ≈ 0.40); the other 22 classes score 0, so macro-F1 is 0.017.<br><br>"
    "<b>Ideal benchmark.</b> Beat 70% accuracy on every class — each class's "
    "recall at least 0.70. Because overall accuracy is the size-weighted average "
    "of those class accuracies, that is also overall accuracy of at least 70%. "
    "F1 also charges false alarms. If precision is 0.70 as well, "
    "F1 = 2 × 0.70 × 0.70 / 1.40 = 0.70 for that class, and macro-F1 is 0.70. "
    "That 0.70 per-class F1 is the number to beat. A class can be 70% correct "
    "and still land under 0.70 F1 if the model calls that class too often."
    "<br><br>"
    "We chose this benchmark because humans can achieve around 95% accuracy on "
    "image identification tasks that ResNet can solve, and we wanted to give "
    "ourselves leeway. ASCII art is stylized drawing that is not always easy to "
    "identify. There is a difference between cartoonish ASCII art that makes up "
    "a lot of the dataset and an ASCII mask over images that would just be in ResNet. "
    "We felt 70% was a fair metric to shoot for, and one that is significantly "
    "higher than just guessing the class that makes up the biggest slice of the "
    "dataset."
)

# ---------------------------------------------------------------------------
# Interactive per-class walkthrough (four models only)
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Walk one class under one model")

per = analysis_per_group()
available = [k for k in MODEL_KEYS if k in set(per["model"])]
default_model = (
    "resnet_layer2_tune" if "resnet_layer2_tune" in available else available[0]
)
model = st.selectbox(
    "Model",
    available,
    index=available.index(default_model),
    format_func=lambda k: MODEL_LABELS.get(k, k),
)
model_rows = per[per["model"] == model].sort_values("support", ascending=False)
class_names = model_rows["name"].tolist()
default_class = "place" if "place" in class_names else class_names[-1]
klass = st.selectbox("Class", class_names, index=class_names.index(default_class))

row = model_rows[model_rows["name"] == klass].iloc[0]
preds = predictions(model)
true_mask = preds["true_name"] == klass
pred_mask = preds["pred_name"] == klass
tp = preds[true_mask & pred_mask]
fn = preds[true_mask & ~pred_mask]
fp = preds[~true_mask & pred_mask]

support = int(row["support"])
correct = int(row["correct"])
precision = float(row["precision"])
recall = float(row["recall"])
f1 = float(row["f1"])
said = len(tp) + len(fp)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Support", support)
m2.metric("Correct (TP)", correct)
m3.metric("Recall", f"{recall:.3f}")
m4.metric("Precision", f"{precision:.3f}")
m5.metric("F1", f"{f1:.3f}")

left, right = st.columns([1, 1])
with left:
    st.markdown("#### Confusion cell for this class")
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=[[len(tp), len(fn)], [len(fp), 0]],
                x=["Pred = class", "Pred ≠ class"],
                y=["True = class", "True ≠ class"],
                text=[[f"TP\n{len(tp)}", f"FN\n{len(fn)}"], [f"FP\n{len(fp)}", "—"]],
                texttemplate="%{text}",
                colorscale=[[0, "#000000"], [0.5, "#1a8f3a"], [1, "#33ff66"]],
                showscale=False,
                hoverinfo="skip",
            )
        ]
    )
    style_fig(fig)
    fig.update_layout(height=320, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        f"""
```
support   = {support}
recall    = {correct} / {support} = {recall:.3f}
precision = {correct} / {said} = {precision:.3f}
F1        = 2·P·R / (P+R) = {f1:.3f}
```
"""
    )
    what_this_means(
        "The four counts are test drawings. Top-left is really this class, and the "
        "model said so. Top-right is really this class, but the model said something "
        "else. Bottom-left is some other class, but the model said this one. "
        "Recall is hits divided by everything that really is the class. "
        "Precision is hits divided by everything the model called this class."
    )

with right:
    st.markdown("#### Worked drawings")
    sections = [
        ("True positives (found)", tp, len(tp)),
        ("False negatives (missed)", fn, len(fn)),
        ("False positives (said this class wrongly)", fp, len(fp)),
    ]
    for label, full, total in sections:
        subset = full.head(4)
        st.markdown(f"**{label}** · showing {len(subset)} of {total}")
        if total == 0:
            st.caption("none")
            continue
        cols = st.columns(min(4, len(subset)))
        for col, (_, r) in zip(cols, subset.iterrows()):
            im = load_render(int(r["id"]))
            with col:
                if im is not None:
                    st.image(im, use_container_width=True)
                st.caption(
                    f"#{int(r['id'])} · true={r['true_name']} · "
                    f"pred={r['pred_name']} · p={r['confidence']:.0%}"
                )

st.markdown("---")
st.markdown("#### Support vs F1")
scatter = model_rows.copy()
scatter["size"] = scatter["support"].clip(lower=1)
fig_s = px.scatter(
    scatter,
    x="support",
    y="f1",
    size="size",
    text="name",
    hover_data=["precision", "recall", "correct"],
    title=f"{MODEL_LABELS.get(model, model)}: F1 against support",
)
fig_s.update_traces(textposition="top center", marker=dict(color=ACCENT, line=dict(width=0)))
fig_s.add_hline(
    y=IDEAL_F1,
    line_dash="dash",
    line_color="#66ff99",
    annotation_text="ideal 0.70 F1",
    annotation_position="top left",
)
style_fig(fig_s)
fig_s.update_layout(height=520)
st.plotly_chart(fig_s, use_container_width=True)

what_this_means(
    "Each dot is one of the 23 groups. Farther right means more test drawings of "
    "that group. Higher means the model both finds the group and does not cry wolf. "
    "Bigger dots are the common groups. A group with only a handful of drawings can "
    "jump from one right or one wrong guess. The line at 0.70 is the per-class bar "
    "from above."
)

macro = float(model_rows["f1"].mean())
label = MODEL_LABELS.get(model, model)
st.markdown(
    f'<div style="background:#0d3d1c;color:#d3d7cf;padding:0.85rem 1rem;'
    f'margin:0.5rem 0 1rem 0;">'
    f"Macro-F1 for <b>{label}</b> = mean of 23 class F1s = "
    f"<b>{macro:.3f}</b> (ideal bar = {IDEAL_F1:.2f})."
    f"</div>",
    unsafe_allow_html=True,
)
st.markdown(
    f"""
**Analysis.** Place, logo, and food are small slices of the locked test
(6, 5, and 13 drawings). F1 on a class that small is a real score, and it is
also one or two drawings: miss every place drawing and F1 is 0; get one of
those six right and recall is already 0.17, before precision even enters.
Macro-F1 then averages that score equally with animal (173 drawings), so a
noisy small class pulls the headline as hard as the biggest class.

For **{klass}** under **{label}**: of the {support} drawings that really are
{klass}, the model got {len(tp)} right and missed {len(fn)}. It also called
{len(fp)} other drawings {klass}. F1 {f1:.2f} is those hits and those false
alarms squeezed into one number.
"""
)
