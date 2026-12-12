"""Appendix: Category-2 side exams, Category-1 scores, Category-3 note."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import (  # noqa: E402
    PRED_MODELS,
    analysis_metrics,
    analysis_per_group,
    base_vs_tune_flip_counts,
    base_vs_tune_metrics,
    base_vs_tune_per_class,
    cat2_to_cat1,
    epoch_curve,
    load_render,
    predictions,
    small_cnn_base_vs_tune_per_class,
    zip_csv,
    zip_names,
    zip_png_bytes,
)
from theme import (  # noqa: E402
    ERR,
    MUTED,
    PHOSPHOR,
    WARN,
    apply_theme,
    banner,
    style_fig,
    terminal_note,
    what_this_means,
    your_analysis,
)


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


st.set_page_config(page_title="Appendix", layout="wide")
apply_theme()
banner("APPENDIX")
st.markdown("### Extra exams outside the main Category-2 story")

terminal_note(
    "Main dashboard pages stay on <b>Category-2 ASCIITune</b> comparisons. "
    "This appendix has three tabs: (1) <b>Category-2 side exams</b> — Eval-only "
    "combined, base vs ASCIITune, and same-family vs jump errors on the locked "
    "697-drawing test; (2) <b>Category-1</b> seven-class page-holdout scores and "
    "learning curves; (3) <b>Category-3</b> note on the dropped 122-name task. "
    "Category-1 and Category-3 accuracy / macro-F1 are <b>not comparable</b> to "
    "the Category-2 comparative analysis page."
)

tab_cat2, tab_cat1, tab_cat3 = st.tabs(
    [
        "Category-2 side exams",
        "Category-1 (7 classes)",
        "Category-3 (122 names)",
    ]
)

# ===========================================================================
# Tab 1 — Category-2 side exams
# ===========================================================================
with tab_cat2:
    st.markdown("## Category-2 side exams")
    terminal_note(
        "Same locked 697-drawing Category-2 test as the main pages. Different "
        "fits (Eval-only vs ASCIITune) and a family-level cut of the mistakes."
    )

    # --- Eval-only combined ---
    st.markdown("#### Eval-only combined")
    what_this_means(
        "Same locked 697-drawing Category-2 test as the Combined Model page, but "
        "the fit used <b>Eval drawings only</b> — no ASCIITune rows. Fusion "
        "helped here; the ASCIITune collapse is on the Combined Model page."
    )

    metrics = analysis_metrics().set_index("model")
    base_row = metrics.loc["combined_from_char"]
    resnet_base = metrics.loc["resnet_layer2"]
    st.markdown(
        f"Locked test · `combined_from_char`: accuracy "
        f"**{float(base_row['accuracy']):.3f}**, macro-F1 "
        f"**{float(base_row['macro_f1']):.3f}** "
        f"({int(base_row['groups_with_zero_correct'])} groups with zero correct). "
        f"Matching Eval-only ResNet layer2: accuracy "
        f"**{float(resnet_base['accuracy']):.3f}**, macro-F1 "
        f"**{float(resnet_base['macro_f1']):.3f}**."
    )

    st.markdown("##### Validation log-loss (boosting rounds)")
    curve = epoch_curve("combined_validation.csv")
    best_i = int(curve["val_loss"].idxmin())
    best_round = int(curve.loc[best_i, "round"])
    best_val = float(curve.loc[best_i, "val_loss"])
    fig_c = go.Figure()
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
        height=380,
        title="Eval-only combined · validation log-loss",
        xaxis_title="boosting round",
        yaxis_title="mlogloss",
    )
    st.plotly_chart(fig_c, use_container_width=True)
    st.caption(
        f"Best validation log-loss {best_val:.3f} at round {best_round} "
        f"(of {int(curve['round'].max())} rounds). Train loss was not exported."
    )
    with st.expander("Round table · combined validation"):
        st.dataframe(curve, use_container_width=True, hide_index=True)

    st.markdown("##### Per-class · `combined_from_char`")
    per = analysis_per_group()
    rows_pg = per[per["model"] == "combined_from_char"].sort_values(
        ["support", "name"], ascending=[False, True]
    )
    st.dataframe(
        rows_pg[["name", "precision", "recall", "f1", "correct", "support"]].round(3),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("##### High-confidence mistakes · `combined_from_char`")
    _show_mistake_gallery(_gallery_mistakes("combined_from_char"))
    if "confusion_combined_from_char.png" in zip_names():
        with st.expander("Confusion PNG · combined_from_char"):
            st.image(zip_png_bytes("confusion_combined_from_char.png"))

    st.markdown(
        f"""
**Reading.** On the Eval-only fit, combined accuracy
**{float(base_row['accuracy']):.3f}** beats ResNet layer2
(**{float(resnet_base['accuracy']):.3f}**), with macro-F1 about tied
(**{float(base_row['macro_f1']):.3f}** vs **{float(resnet_base['macro_f1']):.3f}**).
Characters still add something on the clean fit. That story reverses under
ASCIITune — see the Combined Model page.
"""
    )
    st.page_link("pages/04_Combined_Model.py", label="Open Combined Model →")

    # --- Base vs ASCIITune ---
    st.markdown("---")
    st.markdown("#### Base Category-2 vs ASCIITune-augmented")
    terminal_note(
        "Same locked test set. ResNet and the scratch CNN are refit on ~2.9k weakly "
        "labeled Tune rows; combined XGBoost loses macro-F1 badly under the same regime."
    )
    what_this_means(
        "Eval-only: characters still help when fused with the picture embedding. "
        "With ASCIITune: the picture network improves a lot; the same fusion recipe collapses "
        "(many groups drop to zero recall)."
    )
    your_analysis(
        "Would you add Tune data again? Under what fusion / cleaning rules?",
    )

    bvt = base_vs_tune_metrics()
    long = []
    for _, r in bvt.iterrows():
        pair = r["pair"]
        long.append(
            {"pair": pair, "regime": "base", "metric": "accuracy", "value": r["base_acc"]}
        )
        long.append(
            {"pair": pair, "regime": "tune", "metric": "accuracy", "value": r["tune_acc"]}
        )
        long.append(
            {
                "pair": pair,
                "regime": "base",
                "metric": "macro-F1",
                "value": r["base_macro_f1"],
            }
        )
        long.append(
            {
                "pair": pair,
                "regime": "tune",
                "metric": "macro-F1",
                "value": r["tune_macro_f1"],
            }
        )
    long_df = pd.DataFrame(long)
    fig_b = px.bar(
        long_df,
        x="pair",
        y="value",
        color="regime",
        facet_col="metric",
        barmode="group",
        color_discrete_map={"base": "#1a8f3a", "tune": "#33ff66"},
        title="Base vs ASCIITune",
    )
    style_fig(fig_b)
    fig_b.update_layout(height=420)
    fig_b.update_xaxes(tickangle=25)
    st.plotly_chart(fig_b, use_container_width=True)

    delta = base_vs_tune_per_class().sort_values("delta_f1")
    fig_d = px.bar(
        delta,
        x="delta_f1",
        y="name",
        orientation="h",
        color="delta_f1",
        color_continuous_scale=[[0, "#ff5555"], [0.5, "#000000"], [1, "#33ff66"]],
        title="Per-class F1 delta · layer2 base → layer2 tune",
        hover_data=["support", "f1_base", "f1_tune"],
    )
    style_fig(fig_d)
    fig_d.update_layout(height=620)
    st.plotly_chart(fig_d, use_container_width=True)

    cnn_delta = small_cnn_base_vs_tune_per_class()
    if len(cnn_delta):
        cnn_delta = cnn_delta.sort_values("delta_f1")
        fig_cnn = px.bar(
            cnn_delta,
            x="delta_f1",
            y="name",
            orientation="h",
            color="delta_f1",
            color_continuous_scale=[[0, "#ff5555"], [0.5, "#000000"], [1, "#33ff66"]],
            title="Per-class F1 delta · scratch CNN base → ASCIITune",
            hover_data=["support", "f1_base", "f1_tune"],
        )
        style_fig(fig_cnn)
        fig_cnn.update_layout(height=620)
        st.plotly_chart(fig_cnn, use_container_width=True)

    for name in [
        "base_vs_tune_bars.png",
        "base_vs_tune_f1_delta.png",
        "analysis_metrics_bars.png",
    ]:
        if name in zip_names():
            with st.expander(f"Published figure · {name}"):
                st.image(zip_png_bytes(name))

    st.markdown("##### Locked-test image flips")
    what_this_means(
        "Same 697 drawings for every row. <b>Improved</b> is wrong→right; "
        "<b>regressed</b> is right→wrong; the other two columns are drawings that "
        "did not flip. Net = improved − regressed."
    )

    flips = base_vs_tune_flip_counts()
    table = flips[
        [
            "model",
            "n",
            "base_accuracy",
            "tune_accuracy",
            "improved",
            "regressed",
            "stayed_right",
            "stayed_wrong",
            "net",
        ]
    ].copy()
    table["base_accuracy"] = table["base_accuracy"].map(lambda x: f"{x:.3f}")
    table["tune_accuracy"] = table["tune_accuracy"].map(lambda x: f"{x:.3f}")
    st.dataframe(table, use_container_width=True, hide_index=True)

    long_flip = flips.melt(
        id_vars=["model"],
        value_vars=["improved", "regressed", "stayed_right", "stayed_wrong"],
        var_name="outcome",
        value_name="count",
    )
    fig_flip = px.bar(
        long_flip,
        x="model",
        y="count",
        color="outcome",
        barmode="stack",
        color_discrete_map={
            "improved": PHOSPHOR,
            "regressed": ERR,
            "stayed_right": MUTED,
            "stayed_wrong": WARN,
        },
        title="Locked-test drawings by base→Tune outcome",
        category_orders={
            "model": flips["model"].tolist(),
            "outcome": ["improved", "regressed", "stayed_right", "stayed_wrong"],
        },
    )
    style_fig(fig_flip)
    fig_flip.update_layout(height=420, yaxis_title="drawings", xaxis_title="")
    st.plotly_chart(fig_flip, use_container_width=True)

    char = flips[flips["model"] == "Character-only"].iloc[0]
    cnn = flips[flips["model"] == "Scratch CNN"].iloc[0]
    resnet = flips[flips["model"] == "ResNet layer2"].iloc[0]
    comb = flips[flips["model"] == "Combined"].iloc[0]
    st.markdown(
        f"""
**Analysis.** ASCIITune barely moves the character model: **{int(char['improved'])}**
fixes against **{int(char['regressed'])}** regressions (net **{int(char['net'])}**).
The scratch CNN gains a little (**{int(cnn['improved'])}** improved /
**{int(cnn['regressed'])}** regressed, net **{int(cnn['net'])}**). The ResNet is
the clear winner — **{int(resnet['improved'])}** drawings flipped to correct and
only **{int(resnet['regressed'])}** went the other way (net **{int(resnet['net'])}**,
accuracy {float(resnet['base_accuracy']):.3f} → {float(resnet['tune_accuracy']):.3f}).
Combined is the opposite story: **{int(comb['regressed'])}** regressions beat
**{int(comb['improved'])}** fixes (net **{int(comb['net'])}**), so the same weak
labels that help the picture backbone hurt the fusion head.
"""
    )

    st.markdown("##### ResNet layer2 · cases Tune fixes vs regresses")
    for fname, title in [
        ("tune_fixes_gallery.png", "Cases Tune fixes"),
        ("tune_regressions_gallery.png", "Cases Tune regresses"),
    ]:
        if fname in zip_names():
            st.markdown(f"**{title}**")
            st.image(zip_png_bytes(fname), use_container_width=True)
    st.caption(
        "Picture of the ResNet row above: base wrong → tune right on the left strip, "
        "base right → tune wrong on the right."
    )

    st.page_link("pages/06_Comparative_Analysis.py", label="Open Comparative Analysis →")
    st.page_link("pages/07_Errors.py", label="Open Errors · mistake galleries →")

    # --- Same family or a jump ---
    st.markdown("---")
    st.markdown("#### Same family or a jump")
    terminal_note(
        "Every category-2 group belongs to exactly one category-1 parent. "
        "A near miss stays inside the parent (animal → plant). A jump leaves it "
        "(animal → electronics)."
    )
    what_this_means(
        "Same-family errors are softer mistakes — the model stayed in the right neighborhood. "
        "Jump errors are harder failures. Stacked bars show share of the whole test set."
    )

    parent = cat2_to_cat1()
    family_models = [
        m
        for m in [
            "character_only",
            "resnet_layer2",
            "resnet_layer2_tune",
            "combined_from_char",
            "combined_tune",
            "small_cnn",
        ]
        if m in PRED_MODELS
    ]
    fam_rows = []
    for m in family_models:
        p = predictions(m)
        true_parent = p["true_name"].map(parent)
        pred_parent = p["pred_name"].map(parent)
        correct = p["correct"]
        same = (~correct) & (true_parent == pred_parent)
        jump = (~correct) & (true_parent != pred_parent)
        fam_rows.append(
            {
                "model": m,
                "correct": float(correct.mean()),
                "wrong · same family": float(same.mean()),
                "wrong · jumped family": float(jump.mean()),
            }
        )
    fam = pd.DataFrame(fam_rows)
    long_fam = fam.melt(id_vars="model", var_name="kind", value_name="share")
    fig_f = px.bar(
        long_fam,
        x="model",
        y="share",
        color="kind",
        barmode="stack",
        color_discrete_map={
            "correct": PHOSPHOR,
            "wrong · same family": WARN,
            "wrong · jumped family": ERR,
        },
        title="Error type share of the test set",
    )
    style_fig(fig_f)
    fig_f.update_layout(height=420)
    fig_f.update_xaxes(tickangle=25)
    st.plotly_chart(fig_f, use_container_width=True)

    st.markdown("##### Model disagreement panels")
    terminal_note(
        "Eval-only strips: character, base ResNet layer2, scratch CNN, and "
        "Eval-only combined. These are the cross-modal disagreements from the "
        "analysis export — not the ASCIITune-only galleries on Errors."
    )
    disagree = [
        ("disagree_char_right_resnet_wrong.png", "Character right · ResNet wrong"),
        ("disagree_resnet_right_char_wrong.png", "ResNet right · character wrong"),
        ("disagree_cnn_right_resnet_wrong.png", "CNN right · ResNet wrong"),
        ("disagree_combined_fixes_both_wrong.png", "Combined fixes / both wrong"),
    ]
    for fname, title in disagree:
        if fname in zip_names():
            st.markdown(f"**{title}**")
            st.image(zip_png_bytes(fname), use_container_width=True)
    st.markdown(
        """
**Analysis.** Prefer character-only when the character strip is right and the
picture is wrong — short, glyph-like marks where the string itself is the
content. Prefer the picture when the silhouette carries the subject. The
character page already answers when to trust character-only over the picture
network; these panels are the visual checklist for that call.
"""
    )
    st.page_link(
        "pages/02_Character_Model.py",
        label="Character model · when to trust character-only →",
    )

# ===========================================================================
# Tab 2 — Category-1 (seven-class page-holdout)
# ===========================================================================
with tab_cat1:
    st.markdown("## Category-1 (seven-class page-holdout)")
    terminal_note(
        "These seven-class numbers are a <b>different exam</b> from the 23-group "
        "Category-2 pages — page holdout, not the locked stratified split. "
        "Do not compare accuracy or macro-F1 across tabs."
    )

    st.markdown("#### Overall comparison")
    what_this_means(
        "Character models win early; fine-tuned ResNet is the first picture-only model "
        "that beats character XGBoost overall. Food and symbols stay near zero. "
        "Full per-class tables in the notebook still have TODOs for some picture models."
    )
    cat1 = pd.DataFrame(
        [
            ("Character logistic regression", 0.362, 0.269, "food/symbols near zero"),
            ("Character XGBoost", 0.434, 0.323, "strong baseline; symbols still rare"),
            ("Picture XGBoost 32×32", 0.386, 0.244, "behind characters on macro-F1"),
            ("Small CNN", 0.409, 0.278, "still behind character XGBoost"),
            ("ResNet frozen head", 0.379, 0.284, "food 2/13, symbols 0/7"),
            ("ResNet ft layer4", 0.463, 0.338, "first picture beat on overall"),
            ("ResNet ft layer3+4", 0.478, 0.354, "best Cat-1 documented; rare still weak"),
        ],
        columns=["model", "accuracy", "macro_f1", "note"],
    )
    long_c1 = cat1.melt(
        id_vars="model",
        value_vars=["accuracy", "macro_f1"],
        var_name="metric",
        value_name="score",
    )
    fig_c1 = px.bar(
        long_c1,
        x="score",
        y="model",
        color="metric",
        barmode="group",
        orientation="h",
        title="Category-1 overall scores (from write-up)",
        color_discrete_map={"accuracy": "#1a8f3a", "macro_f1": PHOSPHOR},
    )
    style_fig(fig_c1)
    fig_c1.update_layout(height=420)
    st.plotly_chart(fig_c1, use_container_width=True)
    st.dataframe(cat1, use_container_width=True, hide_index=True)
    your_analysis(
        "In one sentence: when did the picture finally beat the characters on Category-1?",
        "Restate why character features were a strong baseline before transfer learning.",
    )

    st.markdown("---")
    st.markdown("#### Learning curves")
    what_this_means(
        "How scores move as training data grows on the seven-class page-holdout exam. "
        "Character XGBoost still climbs from 50%→100%. Picture XGBoost is flatter. "
        "Symbols correct counts stay tiny — treat them as descriptions, not precise rates."
    )
    cat1_lc = pd.DataFrame(
        [
            ("Character XGBoost", "10%", 278, 0.349, 0.220, 0.0),
            ("Character XGBoost", "25%", 697, 0.403, 0.255, 0.0),
            ("Character XGBoost", "50%", 1394, 0.407, 0.261, 0.0),
            ("Character XGBoost", "100%", 2789, 0.437, 0.327, 1.0),
            ("Character logistic regression", "10%", 278, 0.311, 0.225, 1.0),
            ("Character logistic regression", "25%", 697, 0.321, 0.245, 1.0),
            ("Character logistic regression", "50%", 1394, 0.347, 0.267, 1.7),
            ("Character logistic regression", "100%", 2789, 0.362, 0.269, 2.0),
        ],
        columns=["model", "fraction", "n_train", "accuracy", "macro_f1", "symbols_correct"],
    )
    st.dataframe(cat1_lc, use_container_width=True, hide_index=True)
    pic_lc = pd.DataFrame(
        [
            ("10%", "~0.29", "~0.19", "~0–1 / 7"),
            ("25%", "~0.34", "~0.22", "~0–1 / 7"),
            ("50%", "~0.36", "~0.22", "0 / 7"),
            ("100%", "~0.38", "~0.24", "0 / 7"),
        ],
        columns=["fraction", "accuracy", "macro_f1", "symbols"],
    )
    st.markdown("**Picture XGBoost** (approx., after letterbox renders)")
    st.dataframe(pic_lc, use_container_width=True, hide_index=True)

# ===========================================================================
# Tab 3 — Category-3 (122 names)
# ===========================================================================
with tab_cat3:
    st.markdown("## Category-3 (122 names)")
    st.markdown(
        """
We also tried the 122-name Category-3 task (names with at least eight drawings after
filtering). Many of those names were too thin to score fairly, so we dropped that
exam for the main comparison and stayed on the 23-group Category-2 split. No
Category-3 metric table is in the analysis export; the Data page covers how that
filter and split worked.
"""
    )
    st.page_link("pages/01_Data.py", label="Open Data · Category-3 split →")
    st.caption(
        "Category-3 scores would be a different exam from both the seven-class "
        "page-holdout and the 23-group Category-2 pages."
    )
