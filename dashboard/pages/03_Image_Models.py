"""Category-2 picture models: scratch CNN + ResNet stage curves, then network views."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import (  # noqa: E402
    analysis_metrics,
    epoch_curve,
    zip_csv,
    zip_names,
    zip_png_bytes,
)
from theme import (  # noqa: E402
    ACCENT,
    MUTED,
    PHOSPHOR,
    WARN,
    apply_theme,
    banner,
    style_fig,
    terminal_note,
)

# ASCIITune ResNet epoch logs with matching locked-test rows
RESNET_STAGES = [
    {
        "title": "ResNet · frozen head",
        "file": "resnet_frozen_epochs.csv",
        "test_model": "resnet_frozen_tune",
        "analysis": (
            "This stage keeps the photo network's early layers fixed and only trains a "
            "new last layer for the 23 ASCII groups. Even with the extra ASCIITune "
            "drawings, validation accuracy stays near the majority baseline. A photo "
            "network with only a new last layer cannot name 23 kinds of ASCII art yet."
        ),
    },
    {
        "title": "ResNet · unfreeze layer3 and layer4",
        "file": "resnet_finetuned_epochs.csv",
        "test_model": "resnet_stage2_tune",
        "analysis": (
            "Letting the later layers adapt to ink is where the picture model starts to "
            "work. Validation macro-F1 jumps in this stage, and the locked test score "
            "moves up with it — the network is learning ASCII stroke patterns instead of "
            "only reusing photo features."
        ),
    },
    {
        "title": "ResNet · unfreeze layer2",
        "file": "resnet_finetuned_layer2_epochs.csv",
        "test_model": "resnet_layer2_tune",
        "analysis": (
            "One more block is a small polish. About half the locked test drawings are "
            "right — the best picture-only score on this page. Best validation loss is "
            "already at epoch 1, and training loss sits well below validation loss, so "
            "the network is memorizing some drawings while the test gain over the "
            "previous stage stays modest."
        ),
    },
]

NETWORK_SECTIONS = [
    (
        "ResNet conv1 filters",
        "resnet_conv1_filters.png",
        "The first convolution learns edge-like and stroke-like patterns on the padded "
        "black-on-white ASCII render. Many filters look like short line detectors.",
        "The first patterns are short lines, which matches pipes, dashes, and silhouette "
        "edges in ASCII art. That is what the network looks for before it builds more "
        "abstract shapes.",
    ),
    (
        "ResNet feature maps · id 7",
        "resnet_feature_maps_7.png",
        "Each row is a ResNet stage (layer1…layer4). Columns are the highest-energy "
        "channels. Early maps stay spatial; deeper maps become coarser and more abstract.",
        "Early maps still look like the drawing. Deeper maps are coarser summaries — "
        "the network is packing the ink into fewer, broader clues about which group it is.",
    ),
    (
        "ResNet feature maps · id 2669",
        "resnet_feature_maps_2669.png",
        "Same layout on a hard example. Compare which stages still highlight ink versus "
        "blank padding.",
        "On a hard drawing, watch whether later stages still light up the ink or drift "
        "onto the empty border. Heat on the empty margin is a warning that the model "
        "may be using layout rather than the art.",
    ),
    (
        "Grad-CAM · ResNet layer2",
        "resnet_gradcam.png",
        "Grad-CAM highlights regions that push the predicted class (and the true class, "
        "when shown).",
        "Heat on the ink means the guess is about the drawing. Heat on the empty border "
        "means it is using the margin. Prefer predictions whose heat sits on the strokes.",
    ),
    (
        "Embedding nearest neighbors · base ResNet layer2",
        "embedding_nearest_neighbors.png",
        "Hard mistakes from the Eval-only layer2 ResNet (not the ASCIITune checkpoint). "
        "Each row is a high-confidence error with its four nearest fit neighbors in "
        "embedding space.",
        "If the nearest neighbors match the predicted class, the embedding itself sits "
        "in the wrong neighborhood. If they match the true class, the head threw away a "
        "good embedding. Prefer reading this against Grad-CAM on the same hard ids.",
    ),
    (
        "SmallCNN feature maps · id 7",
        "smallcnn_feature_maps_7.png",
        "The from-scratch 128px CNN on the same drawing, refit with ASCIITune in the "
        "training rows. Fewer stages, and no photo head start.",
        "Fewer steps and no photo head start, so the maps stay simpler. Compare this "
        "with the ResNet maps on the same id to see how much transfer learning changes "
        "what the network attends to.",
    ),
    (
        "SmallCNN feature maps · id 2669",
        "smallcnn_feature_maps_2669.png",
        "SmallCNN activations on the hard example. If both networks focus on the same "
        "corner, the render itself may be ambiguous for that subject.",
        "If both networks light up the same empty corner, the drawing itself is "
        "ambiguous for that subject — the problem is in the pixels, not only in one "
        "architecture.",
    ),
]


def _test_scores(metrics, model_key: str) -> tuple[float | None, float | None]:
    hit = metrics[metrics["model"] == model_key]
    if len(hit) == 0:
        return None, None
    return float(hit.iloc[0]["accuracy"]), float(hit.iloc[0]["macro_f1"])


def _plot_epoch_curve(
    hist,
    title: str,
    *,
    test_acc: float | None,
    test_f1: float | None,
) -> None:
    xcol = "epoch" if "epoch" in hist.columns else hist.columns[0]
    has_train = "train_loss" in hist.columns
    has_val_acc = "val_accuracy" in hist.columns
    has_val_f1 = "val_macro_f1" in hist.columns
    has_val_loss = "val_loss" in hist.columns

    if has_train or has_val_acc:
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Loss", "Accuracy / macro-F1"),
            horizontal_spacing=0.08,
        )
        if has_train:
            fig.add_trace(
                go.Scatter(
                    x=hist[xcol],
                    y=hist["train_loss"],
                    mode="lines+markers",
                    name="train loss",
                    line=dict(color=MUTED),
                ),
                row=1,
                col=1,
            )
        if has_val_loss:
            fig.add_trace(
                go.Scatter(
                    x=hist[xcol],
                    y=hist["val_loss"],
                    mode="lines+markers",
                    name="val loss",
                    line=dict(color=PHOSPHOR),
                ),
                row=1,
                col=1,
            )
            best_ep = int(hist.loc[hist["val_loss"].idxmin(), xcol])
            fig.add_vline(x=best_ep, line_dash="dot", line_color=WARN, row=1, col=1)
            fig.add_vline(x=best_ep, line_dash="dot", line_color=WARN, row=1, col=2)
        if has_val_acc:
            fig.add_trace(
                go.Scatter(
                    x=hist[xcol],
                    y=hist["val_accuracy"],
                    mode="lines+markers",
                    name="val accuracy",
                    line=dict(color=ACCENT),
                ),
                row=1,
                col=2,
            )
        if has_val_f1:
            fig.add_trace(
                go.Scatter(
                    x=hist[xcol],
                    y=hist["val_macro_f1"],
                    mode="lines+markers",
                    name="val macro-F1",
                    line=dict(color=PHOSPHOR),
                ),
                row=1,
                col=2,
            )
        if test_acc is not None:
            fig.add_hline(
                y=test_acc,
                line_dash="dash",
                line_color="#66aa77",
                annotation_text="test acc",
                row=1,
                col=2,
            )
            fig.add_hline(
                y=test_f1,
                line_dash="dash",
                line_color=WARN,
                annotation_text="test F1",
                row=1,
                col=2,
            )
        style_fig(fig)
        fig.update_layout(title=title, height=460, legend=dict(orientation="h", y=-0.15))
        fig.update_xaxes(title_text="epoch", row=1, col=1)
        fig.update_xaxes(title_text="epoch", row=1, col=2)
        st.plotly_chart(fig, use_container_width=True)
        if has_val_loss:
            st.caption(
                f"Best validation loss at epoch {best_ep}. "
                "Test was scored once after training — not every epoch."
            )
    else:
        # Scratch CNN: val loss + val macro-F1 only
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Validation loss", "Validation macro-F1"),
            horizontal_spacing=0.08,
        )
        if has_val_loss:
            fig.add_trace(
                go.Scatter(
                    x=hist[xcol],
                    y=hist["val_loss"],
                    mode="lines+markers",
                    name="val loss",
                    line=dict(color=PHOSPHOR),
                ),
                row=1,
                col=1,
            )
            best_ep = int(hist.loc[hist["val_loss"].idxmin(), xcol])
            fig.add_vline(x=best_ep, line_dash="dot", line_color=WARN, row=1, col=1)
            fig.add_vline(x=best_ep, line_dash="dot", line_color=WARN, row=1, col=2)
        if has_val_f1:
            fig.add_trace(
                go.Scatter(
                    x=hist[xcol],
                    y=hist["val_macro_f1"],
                    mode="lines+markers",
                    name="val macro-F1",
                    line=dict(color=PHOSPHOR),
                ),
                row=1,
                col=2,
            )
        if test_acc is not None:
            fig.add_hline(
                y=test_acc,
                line_dash="dash",
                line_color="#66aa77",
                annotation_text="test acc",
                row=1,
                col=2,
            )
            fig.add_hline(
                y=test_f1,
                line_dash="dash",
                line_color=WARN,
                annotation_text="test F1",
                row=1,
                col=2,
            )
        style_fig(fig)
        fig.update_layout(title=title, height=460, legend=dict(orientation="h", y=-0.15))
        fig.update_xaxes(title_text="epoch", row=1, col=1)
        fig.update_xaxes(title_text="epoch", row=1, col=2)
        st.plotly_chart(fig, use_container_width=True)
        if has_val_loss:
            st.caption(
                f"Best validation loss at epoch {best_ep}. "
                "Test was scored once after training — not every epoch."
            )


st.set_page_config(page_title="Image Models", layout="wide")
apply_theme()
banner("IMAGES")
st.markdown("### Category-2 picture models")

terminal_note(
    "This page covers <b>Category-2 picture models only</b>: the from-scratch SmallCNN "
    "refit on the Eval training split plus ASCIITune, and the ASCIITune ResNet-18 staged "
    "fine-tune (frozen head → layer3/layer4 → layer2). Curves are train/validation by "
    "epoch; dashed lines are the locked 697-drawing test scores after training. "
    "Character and combined models stay on their own pages. Seven-class comparisons "
    "are in the Appendix."
)

metrics = analysis_metrics()

# ---------------------------------------------------------------------------
# Scratch CNN
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### Scratch CNN")
cnn_hist = epoch_curve("small_cnn_epochs.csv")
cnn_acc, cnn_f1 = _test_scores(metrics, "small_cnn")
_plot_epoch_curve(
    cnn_hist,
    "Small CNN from scratch",
    test_acc=cnn_acc,
    test_f1=cnn_f1,
)
if cnn_acc is not None:
    st.caption(
        f"Locked test · accuracy {cnn_acc:.3f} · macro-F1 {cnn_f1:.3f}."
    )
with st.expander("Epoch table · Small CNN"):
    st.dataframe(cnn_hist, use_container_width=True, hide_index=True)
cnn_row = metrics[metrics["model"] == "small_cnn"]
if len(cnn_row) and str(cnn_row.iloc[0].get("run", "")) == "asciitune":
    kept = cnn_row.iloc[0].get("best_epoch")
    try:
        kept_txt = f"epoch {int(kept)}"
    except (TypeError, ValueError):
        kept_txt = "the best validation macro-F1 epoch"
    loss_ep = int(cnn_hist.loc[cnn_hist["val_loss"].idxmin(), "epoch"])
    last_ep = int(cnn_hist["epoch"].max())
    f1_ep = int(cnn_hist.loc[cnn_hist["val_macro_f1"].idxmax(), "epoch"])
    base_row = zip_csv("analysis_test_metrics.csv")
    base_row = base_row[base_row["model"] == "small_cnn"].iloc[0]
    d_acc = float(cnn_row.iloc[0]["accuracy"]) - float(base_row["accuracy"])
    d_f1 = float(cnn_row.iloc[0]["macro_f1"]) - float(base_row["macro_f1"])
    if loss_ep == last_ep:
        loss_note = (
            f"Lowest validation loss is still epoch {loss_ep}, the last epoch logged, "
            "so the cap stopped the run while loss was falling."
        )
    else:
        loss_note = (
            f"Lowest validation loss is epoch {loss_ep}. The kept weights are "
            f"validation macro-F1 at epoch {f1_ep}, the same selection rule as the "
            "Eval-only SmallCNN."
        )
    st.markdown(
        f"""
This network started from random weights — no photo pretraining. Fit is the Category-2
training split plus 2,865 weakly labeled ASCIITune rows. Validation and the locked test
stay Eval-only. Kept weights are {kept_txt}. {loss_note}

Against the Eval-only SmallCNN (accuracy {float(base_row['accuracy']):.3f}, macro-F1
{float(base_row['macro_f1']):.3f}), ASCIITune changes locked-test accuracy by
{d_acc:+.3f} and macro-F1 by {d_f1:+.3f}. On the locked test set it is right on
{float(cnn_row.iloc[0]['accuracy']):.1%} of drawings.
"""
    )
else:
    st.markdown(
        """
This network started from random weights and only saw the Eval Category-2 drawings —
no photo pretraining. The best validation loss is at the last epoch, so training hit
the epoch cap while validation was still improving. On the locked test set it is right
about one drawing in three.
"""
    )

# ---------------------------------------------------------------------------
# ResNet stages (ASCIITune)
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### ASCIITune ResNet · all stages")
st.markdown(
    "ResNet-18 fine-tuned on the Category-2 fit set plus weakly labeled ASCIITune rows. "
    "Each chart is one stage of the recipe. Horizontal dashed lines are that stage's "
    "locked-test accuracy and macro-F1."
)

for stage in RESNET_STAGES:
    st.markdown(f"##### {stage['title']}")
    hist = epoch_curve(stage["file"])
    test_acc, test_f1 = _test_scores(metrics, stage["test_model"])
    _plot_epoch_curve(
        hist,
        stage["title"],
        test_acc=test_acc,
        test_f1=test_f1,
    )
    if test_acc is not None:
        st.caption(
            f"Locked test ({stage['test_model']}) · "
            f"accuracy {test_acc:.3f} · macro-F1 {test_f1:.3f}."
        )
    with st.expander(f"Epoch table · {stage['title']}"):
        st.dataframe(hist, use_container_width=True, hide_index=True)
    st.markdown(stage["analysis"])
    st.markdown("")

# ---------------------------------------------------------------------------
# Inside the network
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("#### What the CNN learned")
_assets = Path(__file__).resolve().parents[1] / "assets"
terminal_note(
    "ResNet filters, feature maps, and Grad-CAM are the Category-2 analysis export. "
    "SmallCNN maps are regenerated from the ASCIITune checkpoint when that file is "
    "on disk, on the same drawing ids."
)

for title, fname, blurb, analysis in NETWORK_SECTIONS:
    st.markdown(f"##### {title}")
    st.markdown(f'<p class="muted">{blurb}</p>', unsafe_allow_html=True)
    local_fig = _assets / fname
    if local_fig.is_file():
        st.image(local_fig.read_bytes(), use_container_width=True)
    elif fname in zip_names():
        st.image(zip_png_bytes(fname), use_container_width=True)
    else:
        st.warning(f"Missing figure: {fname}")
    st.markdown(analysis)
    st.markdown("---")
