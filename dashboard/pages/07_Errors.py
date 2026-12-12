"""Category-2 mistakes for the four main models."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import (  # noqa: E402
    analysis_metrics,
    drawings,
    gallery_mistakes,
    load_render,
    zip_names,
    zip_png_bytes,
)
from theme import ERR, apply_theme, banner, terminal_note, what_this_means  # noqa: E402

ERROR_MODELS = [
    ("character_only", "Character-only", None),
    ("small_cnn", "Scratch CNN · ASCIITune", None),
    (
        "resnet_layer2_tune",
        "ResNet layer2 · ASCIITune",
        "gallery_mistakes_resnet_layer2_tune.png",
    ),
    ("combined_tune", "Combined · ASCIITune", "gallery_mistakes_combined_tune.png"),
]


def show_gallery(frame: pd.DataFrame, n: int = 8) -> None:
    frame = frame.head(n)
    if len(frame) == 0:
        st.caption("no rows")
        return
    arts = drawings().set_index("id")
    cols = st.columns(min(4, len(frame)))
    for i, (_, r) in enumerate(frame.iterrows()):
        col = cols[i % len(cols)]
        did = int(r["id"])
        im = load_render(did)
        with col:
            if im is not None:
                st.image(im, use_container_width=True)
            conf = float(r["confidence"]) if "confidence" in r else float("nan")
            st.caption(
                f"#{did} · true={r.get('true_name', '?')} · pred={r.get('pred_name', '?')} · "
                f"p={conf:.0%}"
            )
            if did in arts.index:
                with st.expander("ascii", expanded=False):
                    st.code(str(arts.loc[did, "ascii_art"])[:800], language=None)


st.set_page_config(page_title="Errors", layout="wide")
apply_theme()
banner("ERRORS", color=ERR)
st.markdown("### Mistakes and hard cases")

terminal_note(
    "High-confidence mistakes for the four Category-2 models: character-only, "
    "scratch CNN, ASCIITune ResNet (<code>resnet_layer2_tune</code>), and "
    "combined."
)

metrics = analysis_metrics().set_index("model")

for model_key, title, png_name in ERROR_MODELS:
    st.markdown("---")
    st.markdown(f"#### Highest-confidence mistakes · {title}")
    gal = gallery_mistakes(model_key)
    show_gallery(gal, n=8)
    if png_name and png_name in zip_names():
        with st.expander(f"Published PNG · {png_name}"):
            st.image(zip_png_bytes(png_name))

    if model_key == "character_only":
        st.markdown(
            """
The character model's sure mistakes sit on neighbor labels a person
might also argue. Yes, it's a place, but it's defined by a lot of furniture.
`event` feels like a mislabel, or too nebulous a label, and we could see it as
`place` or `building`. Stroke recipes overlap across those groups, so high
confidence does not mean a clean separation in the character fingerprint.
"""
        )
    elif model_key == "small_cnn":
        row = metrics.loc["small_cnn"] if "small_cnn" in metrics.index else None
        bits = ""
        if row is not None:
            bits = (
                f" Locked-test accuracy **{float(row['accuracy']):.3f}**, "
                f"macro-F1 **{float(row['macro_f1']):.3f}**."
            )
        st.markdown(
            f"""
 The sure mistakes are high-confidence jumps between unlike groups:
plant called object (and the reverse), transportation called character, activity
called transportation, nature called occupation, and building called transportation
or electronics.{bits}.
"""
        )
    elif model_key == "resnet_layer2_tune":
        st.markdown(
            """
Some of these are from odd labeling. Once again, a place is defined by
furniture. `occupation` seems like a weird label in general, but a better fit
for Santa than `event`. That `activity` is surfing, but the model probably
found the waves as `nature`.
"""
        )
        st.markdown("##### Grad-CAM · guessed class vs true class")
        what_this_means(
            "Left is the drawing. Middle is where the network looked for the class "
            "it guessed. Right is where it looked for the true class. A hot middle "
            "and a flat right means the guess has a place to point, and the true "
            "label does not."
        )
        gradcam_dir = Path(__file__).resolve().parents[1] / "assets" / "gradcam"
        gradcam_cases = [
            (
                2716,
                "place",
                "furniture",
                "The room is mostly a sink and cabinets.",
            ),
            (
                1620,
                "event",
                "occupation",
                "Santa is a person in a suit, labeled as a holiday.",
            ),
            (
                81,
                "activity",
                "nature",
                "Surfing. The nature guess spreads across the figure and the waves.",
            ),
        ]
        for did, true_name, pred_name, note in gradcam_cases:
            st.markdown(
                f"**#{did}** · true `{true_name}` · guessed `{pred_name}`. {note}"
            )
            drawing_col, pred_col, true_col = st.columns(3)
            drawing = load_render(did)
            pred_cam = gradcam_dir / f"{did}_pred.png"
            true_cam = gradcam_dir / f"{did}_true.png"
            with drawing_col:
                if drawing is not None:
                    st.image(drawing, caption="drawing", use_container_width=True)
            with pred_col:
                if pred_cam.is_file():
                    st.image(
                        pred_cam.read_bytes(),
                        caption=f"looked for {pred_name}",
                        use_container_width=True,
                    )
            with true_col:
                if true_cam.is_file():
                    st.image(
                        true_cam.read_bytes(),
                        caption=f"looked for {true_name}",
                        use_container_width=True,
                    )
    else:
        st.markdown(
            """
Combined's sure mistakes sit on top of a head that over-predicts
`animal`. 
"""
        )

st.markdown("---")
st.markdown("#### Embedding nearest neighbors")
terminal_note(
    "Each row is a high-confidence ASCIITune ResNet mistake and its four nearest "
    "fit drawings in embedding space. Neighbors come from the Eval fit set plus "
    "the ASCIITune fit rows."
)
what_this_means(
    "Neighbors that look like the <b>predicted</b> class mean the embedding itself "
    "sits in the wrong neighborhood. Neighbors that look like the <b>true</b> class "
    "mean the head threw away a good embedding."
)
tune_nn = Path(__file__).resolve().parents[1] / "assets" / "embedding_nearest_neighbors_tune.png"
if tune_nn.is_file():
    st.image(tune_nn.read_bytes(), use_container_width=True)
    st.caption(
        "ASCIITune ResNet hard errors · cosine nearest neighbors in the Eval fit set "
        "plus ASCIITune fit rows."
    )
st.markdown(
    """
The embedding grouped lookalikes. The bathroom (#2716, place called
furniture) sits with toilets and sinks, and one neighbor is essentially a copy.
Santa (#1620, event called occupation) sits with people. The surfer (#81, activity
called nature) sits with waves. The portrait of the animal (#636, animal called character) was asciified like the 
characters so it was grouped with the other characters. The picture is inside the other pile. Place and furniture, event and
occupation, and activity and nature overlap because the drawings and the labels
do.
"""
)
