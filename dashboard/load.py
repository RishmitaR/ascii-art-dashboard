"""Cached loaders for dashboard artifacts."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "experiments" / "asciitune_category2_analysis_exports.zip"
CAT2_SPLIT = ROOT / "data" / "processed" / "category2_split.csv"
ASCIITUNE_FIT = ROOT / "data" / "processed" / "asciitune_category2_fit.csv"
CHAR_IMPORTANCE = (
    ROOT / "dashboard" / "assets" / "category2_character_feature_importance.csv"
)
CHAR_TRAIN_VAL = (
    ROOT / "dashboard" / "assets" / "category2_character_train_val.csv"
)
CHAR_TUNE_METRICS = (
    ROOT / "dashboard" / "assets" / "category2_character_tune_metrics.csv"
)
CHAR_TUNE_PER_GROUP = (
    ROOT / "dashboard" / "assets" / "category2_character_tune_per_group.csv"
)
CHAR_TUNE_PREDS = (
    ROOT / "dashboard" / "assets" / "category2_character_tune_test_predictions.csv"
)
CHAR_TUNE_GALLERY = (
    ROOT / "dashboard" / "assets" / "category2_character_tune_gallery_mistakes.csv"
)
CHAR_TUNE_VOCAB = (
    ROOT / "dashboard" / "assets" / "category2_character_tune_vocabulary.json"
)
CNN_TUNE_EPOCHS = (
    ROOT / "dashboard" / "assets" / "category2_small_cnn_tune_epochs.csv"
)
CNN_TUNE_METRICS = (
    ROOT / "dashboard" / "assets" / "category2_small_cnn_tune_metrics.csv"
)
CNN_TUNE_PER_GROUP = (
    ROOT / "dashboard" / "assets" / "category2_small_cnn_tune_per_group.csv"
)
CNN_TUNE_PREDS = (
    ROOT / "dashboard" / "assets" / "category2_small_cnn_tune_test_predictions.csv"
)
CNN_TUNE_GALLERY = (
    ROOT / "dashboard" / "assets" / "category2_small_cnn_tune_gallery_mistakes.csv"
)
TEST_JSONL = ROOT / "data" / "test.jsonl"
RENDERS = ROOT / "experiments" / "asciieval_category2" / "renders" / "224"
# Prefer the ASCIITune-expanded fit vocabulary when present.
VOCAB = (
    CHAR_TUNE_VOCAB
    if CHAR_TUNE_VOCAB.is_file()
    else ROOT / "experiments" / "asciieval_category2" / "features" / "character_vocabulary.json"
)
CLASSES = ROOT / "data" / "processed" / "classes.json"

_STROKES = {
    "pipe": "|",
    "hyphen": "-",
    "underscore": "_",
    "slash": "/",
    "backslash": "\\",
    "lparen": "(",
    "rparen": ")",
}

SEED = 382
MIN_CAT3 = 8

# Published Category-1 train/test counts from split_note.md
CAT1_SPLIT_COUNTS = pd.DataFrame(
    [
        ("animals & natural", 890, 222),
        ("objects", 609, 152),
        ("smileys & people", 509, 127),
        ("activity", 374, 94),
        ("travel & places", 324, 81),
        ("food & drink", 53, 13),
        ("symbols", 30, 7),
    ],
    columns=["class", "train", "test"],
)

# Prediction files available in the analysis zip
PRED_MODELS = [
    "resnet_layer2_tune",
    "resnet_layer2",
    "resnet_stage2_tune",
    "resnet_stage2",
    "resnet_frozen_tune",
    "resnet_frozen",
    "character_only",
    "combined_from_char",
    "combined_tune",
    "small_cnn",
]

CURVE_SPECS = {
    "ResNet frozen": {
        "file": "resnet_frozen_epochs.csv",
        "kind": "epoch",
        "test_model": "resnet_frozen",
    },
    "ResNet stage-2 fine-tune": {
        "file": "resnet_finetuned_epochs.csv",
        "kind": "epoch",
        "test_model": "resnet_stage2",
    },
    "ResNet layer2 fine-tune": {
        "file": "resnet_finetuned_layer2_epochs.csv",
        "kind": "epoch",
        "test_model": "resnet_layer2",
    },
    "Small CNN": {
        "file": "small_cnn_epochs.csv",
        "kind": "epoch",
        "test_model": "small_cnn",
    },
    "Combined XGBoost (boosting rounds)": {
        "file": "combined_validation.csv",
        "kind": "round",
        "test_model": "combined_from_char",
    },
}


@st.cache_resource(show_spinner=False)
def _zip_handle() -> zipfile.ZipFile:
    return zipfile.ZipFile(ZIP_PATH)


@st.cache_data(show_spinner=False)
def zip_csv(name: str) -> pd.DataFrame:
    with _zip_handle().open(name) as f:
        return pd.read_csv(f)


@st.cache_data(show_spinner=False)
def zip_png_bytes(name: str) -> bytes:
    return _zip_handle().read(name)


@st.cache_data(show_spinner=False)
def zip_names() -> list[str]:
    return _zip_handle().namelist()


def _replace_model(frame: pd.DataFrame, model: str, path: Path) -> pd.DataFrame:
    if not path.is_file():
        return frame
    tune = pd.read_csv(path)
    keep = frame[frame["model"] != model]
    return pd.concat([keep, tune], ignore_index=True)


@st.cache_data(show_spinner=False)
def analysis_metrics() -> pd.DataFrame:
    """Zip metrics with ASCIITune refits for the character model and the scratch CNN."""
    frame = zip_csv("analysis_test_metrics.csv")
    frame = _replace_model(frame, "character_only", CHAR_TUNE_METRICS)
    return _replace_model(frame, "small_cnn", CNN_TUNE_METRICS)


@st.cache_data(show_spinner=False)
def analysis_per_group() -> pd.DataFrame:
    """Zip per-group scores with ASCIITune refits for character and scratch CNN."""
    frame = zip_csv("analysis_per_group.csv")
    frame = _replace_model(frame, "character_only", CHAR_TUNE_PER_GROUP)
    return _replace_model(frame, "small_cnn", CNN_TUNE_PER_GROUP)


@st.cache_data(show_spinner=False)
def base_vs_tune_metrics() -> pd.DataFrame:
    frame = zip_csv("base_vs_tune_metrics.csv")
    if not CNN_TUNE_METRICS.is_file():
        return frame
    base = zip_csv("analysis_test_metrics.csv")
    base_row = base[base["model"] == "small_cnn"].iloc[0]
    tune = pd.read_csv(CNN_TUNE_METRICS).iloc[0]
    extra = pd.DataFrame(
        [
            {
                "pair": "small_cnn → ASCIITune",
                "base_acc": float(base_row["accuracy"]),
                "tune_acc": float(tune["accuracy"]),
                "delta_acc": float(tune["accuracy"]) - float(base_row["accuracy"]),
                "base_macro_f1": float(base_row["macro_f1"]),
                "tune_macro_f1": float(tune["macro_f1"]),
                "delta_macro_f1": float(tune["macro_f1"]) - float(base_row["macro_f1"]),
                "base_macro_precision": float(base_row["macro_precision"]),
                "tune_macro_precision": float(tune["macro_precision"]),
                "base_macro_recall": float(base_row["macro_recall"]),
                "tune_macro_recall": float(tune["macro_recall"]),
            }
        ]
    )
    return pd.concat([frame, extra], ignore_index=True)


@st.cache_data(show_spinner=False)
def base_vs_tune_per_class() -> pd.DataFrame:
    return zip_csv("base_vs_tune_per_class_layer2.csv")


@st.cache_data(show_spinner=False)
def small_cnn_base_vs_tune_per_class() -> pd.DataFrame:
    """Per-group F1 change when the scratch CNN is refit with ASCIITune."""
    if not CNN_TUNE_PER_GROUP.is_file():
        return pd.DataFrame()
    base = zip_csv("analysis_per_group.csv")
    base = base.loc[
        base["model"] == "small_cnn", ["name", "f1", "recall", "support"]
    ].rename(columns={"f1": "f1_base", "recall": "recall_base"})
    tune = pd.read_csv(CNN_TUNE_PER_GROUP)[["name", "f1", "recall"]].rename(
        columns={"f1": "f1_tune", "recall": "recall_tune"}
    )
    merged = base.merge(tune, on="name")
    merged["delta_f1"] = merged["f1_tune"] - merged["f1_base"]
    return merged


@st.cache_data(show_spinner=False)
def category2_split() -> pd.DataFrame:
    return pd.read_csv(CAT2_SPLIT)


@st.cache_data(show_spinner=False)
def classes() -> list[str]:
    return json.loads(CLASSES.read_text())


@st.cache_data(show_spinner=False)
def character_vocab() -> list[str]:
    return json.loads(VOCAB.read_text())


@st.cache_data(show_spinner=False)
def drawings() -> pd.DataFrame:
    """Rebuild the locked Category-2 id table from test.jsonl."""
    raw = pd.read_json(TEST_JSONL, lines=True, dtype=False)
    unique = (
        raw[["ascii_art", "category-1", "category-2", "category-3", "url", "style"]]
        .drop_duplicates("ascii_art", keep="first")
        .reset_index(drop=True)
    )
    unique.index.name = "id"
    unique = unique.reset_index()
    unique["n_lines"] = unique["ascii_art"].map(lambda s: len(str(s).split("\n")))
    unique["n_chars"] = unique["ascii_art"].map(lambda s: len(str(s)))
    return unique


@st.cache_data(show_spinner=False)
def cat2_to_cat1() -> dict[str, str]:
    d = drawings()
    mapping = (
        d.groupby("category-2")["category-1"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    return mapping


@st.cache_data(show_spinner=False)
def predictions(model: str) -> pd.DataFrame:
    if model == "character_only" and CHAR_TUNE_PREDS.is_file():
        df = pd.read_csv(CHAR_TUNE_PREDS)
    elif model == "small_cnn" and CNN_TUNE_PREDS.is_file():
        df = pd.read_csv(CNN_TUNE_PREDS)
    else:
        df = zip_csv(f"{model}_test_predictions.csv")
    df["correct"] = df["true_name"] == df["pred_name"]
    return df


@st.cache_data(show_spinner=False)
def base_predictions(model: str) -> pd.DataFrame:
    """Eval-only locked-test predictions from the analysis zip (never the ASCIITune asset)."""
    df = zip_csv(f"{model}_test_predictions.csv")
    df["correct"] = df["true_name"] == df["pred_name"]
    return df


@st.cache_data(show_spinner=False)
def character_gallery_mistakes() -> pd.DataFrame:
    """High-confidence mistakes for the ASCIITune character-only model."""
    if CHAR_TUNE_GALLERY.is_file():
        return pd.read_csv(CHAR_TUNE_GALLERY)
    return zip_csv("gallery_mistakes_character_only.csv")


@st.cache_data(show_spinner=False)
def gallery_mistakes(model: str) -> pd.DataFrame:
    """Eight highest-confidence mistakes for a Category-2 model."""
    if model == "character_only":
        return character_gallery_mistakes()
    if model == "small_cnn" and CNN_TUNE_GALLERY.is_file():
        return pd.read_csv(CNN_TUNE_GALLERY)
    fname = f"gallery_mistakes_{model}.csv"
    if fname in zip_names():
        return zip_csv(fname)
    preds = predictions(model)
    return (
        preds[~preds["correct"]]
        .nlargest(8, "confidence")[["id", "true_name", "pred_name", "confidence"]]
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def base_vs_tune_flip_counts() -> pd.DataFrame:
    """Per-image base→ASCIITune flips on the locked Category-2 test set."""
    pairs = [
        ("Character-only", "character_only", "character_only"),
        ("Scratch CNN", "small_cnn", "small_cnn"),
        ("ResNet layer2", "resnet_layer2", "resnet_layer2_tune"),
        ("Combined", "combined_from_char", "combined_tune"),
    ]
    rows = []
    for label, base_key, tune_key in pairs:
        base = base_predictions(base_key)[["id", "true_name", "pred_name", "correct"]].rename(
            columns={"correct": "base_ok", "pred_name": "pred_base", "true_name": "true_name"}
        )
        tune = predictions(tune_key)[["id", "pred_name", "correct"]].rename(
            columns={"correct": "tune_ok", "pred_name": "pred_tune"}
        )
        merged = base.merge(tune, on="id", how="inner")
        improved = (~merged["base_ok"]) & merged["tune_ok"]
        regressed = merged["base_ok"] & (~merged["tune_ok"])
        stayed_right = merged["base_ok"] & merged["tune_ok"]
        stayed_wrong = (~merged["base_ok"]) & (~merged["tune_ok"])
        rows.append(
            {
                "model": label,
                "base_key": base_key,
                "tune_key": tune_key,
                "n": len(merged),
                "base_accuracy": float(merged["base_ok"].mean()),
                "tune_accuracy": float(merged["tune_ok"].mean()),
                "improved": int(improved.sum()),
                "regressed": int(regressed.sum()),
                "stayed_right": int(stayed_right.sum()),
                "stayed_wrong": int(stayed_wrong.sum()),
                "net": int(improved.sum() - regressed.sum()),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def epoch_curve(file: str) -> pd.DataFrame:
    if (
        file == "small_cnn_epochs.csv"
        and CNN_TUNE_METRICS.is_file()
        and CNN_TUNE_EPOCHS.is_file()
    ):
        return pd.read_csv(CNN_TUNE_EPOCHS)
    return zip_csv(file)


def render_path(drawing_id: int) -> Path | None:
    path = RENDERS / f"{int(drawing_id)}.png"
    return path if path.is_file() else None


@st.cache_data(show_spinner=False)
def load_render(drawing_id: int) -> Image.Image | None:
    path = render_path(drawing_id)
    if path is None:
        return None
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def _validation_holdout(pool: pd.DataFrame, fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    sizes = pool.groupby("y").size()
    total = int(np.ceil(len(pool) * fraction))
    ideal = sizes * (total / len(pool))
    quota = np.floor(ideal).astype(int).clip(lower=1, upper=sizes - 1)
    while quota.sum() < total:
        quota[(ideal - quota).where(quota < sizes - 1).idxmax()] += 1
    while quota.sum() > total:
        quota[(quota - ideal).where(quota > 1).idxmax()] -= 1
    rng = np.random.default_rng(seed)
    indices = np.concatenate(
        [
            rng.choice(group.index, size=int(quota.at[y]), replace=False)
            for y, group in pool.groupby("y")
        ]
    )
    return pool.drop(indices), pool.loc[indices]


@st.cache_data(show_spinner=False)
def category3_split() -> tuple[pd.DataFrame, int]:
    """Recompute Specific notebook split: names with >=8 drawings, stratified."""
    d = drawings()
    counts = d["category-3"].value_counts()
    keep_names = counts[counts >= MIN_CAT3].index
    rare = int((~d["category-3"].isin(keep_names)).sum())
    kept = d[d["category-3"].isin(keep_names)].copy()
    classes_ = sorted(kept["category-3"].unique())
    name_to_y = {name: i for i, name in enumerate(classes_)}
    kept["y"] = kept["category-3"].map(name_to_y)
    kept["name"] = kept["category-3"]
    train_pool, test = train_test_split(
        kept, test_size=0.20, stratify=kept["y"], random_state=SEED
    )
    fit, val = _validation_holdout(train_pool, fraction=0.10, seed=SEED)
    parts = {"fit": fit, "validation": val, "test": test}
    manifest = pd.concat(
        [frame.assign(split=key) for key, frame in parts.items()]
    ).sort_values("id")
    return manifest[["id", "name", "y", "split"]], rare


@st.cache_data(show_spinner=False)
def taxonomy_counts() -> pd.DataFrame:
    d = drawings()
    rows = []
    for _, row in d.iterrows():
        rows.append(
            {
                "category-1": row["category-1"],
                "category-2": row["category-2"],
                "category-3": row["category-3"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def character_fingerprints() -> pd.DataFrame:
    d = drawings()
    strokes = {
        "pipe": "|",
        "hyphen": "-",
        "underscore": "_",
        "slash": "/",
        "backslash": "\\",
        "lparen": "(",
        "rparen": ")",
    }
    rows = []
    for _, row in d.iterrows():
        art = str(row["ascii_art"])
        counts = Counter(art)
        n = max(1, len(art))
        lines = art.split("\n")
        width = max((len(line) for line in lines), default=1)
        ink = sum(len(line) - line.count(" ") for line in lines)
        feat = {
            "category-2": row["category-2"],
            "space_share": counts[" "] / n,
            "ink": ink / max(1, len(lines) * width),
        }
        for key, ch in strokes.items():
            feat[key] = counts[ch] / n
        rows.append(feat)
    frame = pd.DataFrame(rows)
    return frame.groupby("category-2", as_index=False).mean(numeric_only=True)


def example_drawing_id() -> int:
    """Pick a short animal drawing with a render on disk."""
    d = drawings()
    split = category2_split()
    merged = d.merge(split[["id", "split"]], on="id")
    candidates = merged[
        (merged["category-2"] == "animal") & (merged["split"] == "test") & (merged["n_lines"] <= 20)
    ]
    for did in candidates["id"].head(30):
        if render_path(int(did)) is not None:
            return int(did)
    for did in merged["id"].head(50):
        if render_path(int(did)) is not None:
            return int(did)
    return int(merged["id"].iloc[0])


def _freq_name(ch: str) -> str:
    if ch.isascii() and ch.isalnum():
        return f"freq_{ch}"
    return f"freq_u{ord(ch):04X}"


def truncate_art(art: str, max_chars: int = 48) -> str:
    text = str(art).replace("\n", "⏎")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


@st.cache_data(show_spinner=False)
def drawings_preview(n: int = 5) -> pd.DataFrame:
    d = drawings().head(n).copy()
    d["ascii_art"] = d["ascii_art"].map(truncate_art)
    return d[["id", "ascii_art", "category-1", "category-2", "category-3", "n_lines", "n_chars"]]


@st.cache_data(show_spinner=False)
def asciitune_fit() -> pd.DataFrame:
    return pd.read_csv(ASCIITUNE_FIT)


@st.cache_data(show_spinner=False)
def asciitune_preview(n: int = 5) -> pd.DataFrame:
    frame = asciitune_fit().head(n).copy()
    frame["ascii_art"] = frame["ascii_art"].map(truncate_art)
    return frame[["id", "ascii_art", "name", "y", "concept", "source"]]


@st.cache_data(show_spinner=False)
def asciitune_adds_by_group() -> pd.DataFrame:
    frame = asciitune_fit()
    counts = (
        frame.groupby("name", as_index=False)
        .size()
        .rename(columns={"size": "new_fit_rows"})
        .sort_values("new_fit_rows", ascending=True)
    )
    return counts


@st.cache_data(show_spinner=False)
def asciitune_mcq_example() -> dict:
    """A short kept ASCIITune row: ascii art + four MCQ choices + correct concept."""
    # Prefer the first kept fit row that still has a short drawing in train.jsonl.
    fit = asciitune_fit()
    kept_concepts = set(fit["concept"].unique())
    with open(ROOT / "data" / "train.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            choices = row["choices"]
            labels = row["labels"]
            concept = choices[labels.index(1)]
            art = str(row["ascii_art"])
            if concept not in kept_concepts:
                continue
            if len(art.splitlines()) > 18 or len(art) > 800:
                continue
            mapped = fit.loc[fit["concept"] == concept, "name"].iloc[0]
            return {
                "ascii_art": art,
                "choices": list(choices),
                "labels": list(labels),
                "concept": concept,
                "mapped_category2": str(mapped),
                "url": row.get("url", ""),
            }
    # Fallback: first fit row’s concept only.
    first = fit.iloc[0]
    return {
        "ascii_art": str(first["ascii_art"]),
        "choices": [str(first["concept"])],
        "labels": [1],
        "concept": str(first["concept"]),
        "mapped_category2": str(first["name"]),
        "url": "",
    }


@st.cache_data(show_spinner=False)
def asciitune_drop_summary() -> pd.DataFrame:
    """Counts behind the three drop reasons (from the published summary)."""
    return pd.DataFrame(
        [
            {
                "reason": "concept not in Eval category-3 map",
                "rows": 8909,
                "note": "2,070 unique concepts (e.g. text, fontset, border) never appear as Eval names",
            },
            {
                "reason": "ascii_art already in Eval",
                "rows": 33,
                "note": "exact string overlap with ASCIIEval — would leak into the locked test exam",
            },
            {
                "reason": "duplicate ascii_art inside Tune",
                "rows": 29,
                "note": "keep the first copy only",
            },
        ]
    )


def char_features_for_art(art: str, vocab: list[str] | None = None) -> dict[str, float]:
    vocab = vocab if vocab is not None else character_vocab()
    counts = Counter(art)
    n = max(1, len(art))
    lines = art.split("\n")
    width = max((len(line) for line in lines), default=1)
    ink = sum(len(line) - line.count(" ") for line in lines)
    row = {_freq_name(ch): counts[ch] / n for ch in vocab}
    row.update({f"n_{key}": float(counts[ch]) for key, ch in _STROKES.items()})
    row.update(
        space_share=counts[" "] / n,
        n_lines=float(len(lines)),
        max_line_len=float(width),
        aspect=len(lines) / max(1, width),
        ink=ink / max(1, len(lines) * width),
        n_chars=float(n),
    )
    return row


@st.cache_data(show_spinner=False)
def character_feature_preview(drawing_id: int, top_freq: int = 8) -> pd.DataFrame:
    """Structural fields plus the highest frequency columns for one drawing."""
    d = drawings()
    row = d.loc[d["id"] == drawing_id].iloc[0]
    feats = char_features_for_art(str(row["ascii_art"]))
    structural = [
        "space_share",
        "n_pipe",
        "n_hyphen",
        "n_underscore",
        "n_slash",
        "n_backslash",
        "n_lparen",
        "n_rparen",
        "n_lines",
        "max_line_len",
        "aspect",
        "ink",
        "n_chars",
    ]
    freq_items = sorted(
        ((k, v) for k, v in feats.items() if k.startswith("freq_")),
        key=lambda kv: -kv[1],
    )[:top_freq]
    rows = [{"feature": name, "value": feats[name]} for name in structural]
    rows.extend({"feature": name, "value": value} for name, value in freq_items)
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def character_importance() -> pd.DataFrame:
    """Top features from the Category-2 character-only XGBoost (gain / sklearn importances)."""
    return pd.read_csv(CHAR_IMPORTANCE)


@st.cache_data(show_spinner=False)
def character_train_val_curve() -> pd.DataFrame:
    """Boosting-round train/val mlogloss for Category-2 character-only XGBoost."""
    return pd.read_csv(CHAR_TRAIN_VAL)


def _affine_demo(img: Image.Image) -> Image.Image:
    """Fixed mid-range shift/scale/shear matching the Category-2 fit transform recipe."""
    w, h = img.size
    # ~5% translate, scale ~0.95, small shear — one deterministic demo, not random.
    dx, dy = int(0.05 * w), int(-0.04 * h)
    scale = 0.95
    shear = 0.05
    cx, cy = w / 2, h / 2
    # Map output coords -> source coords for PIL AFFINE.
    a = scale
    b = shear
    c = cx - a * (cx + dx) - b * (cy + dy)
    d = 0.0
    e = scale
    f = cy - d * (cx + dx) - e * (cy + dy)
    return img.transform(
        img.size,
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=(255, 255, 255),
    )


@st.cache_data(show_spinner=False)
def transform_demo_images(drawing_id: int) -> dict[str, Image.Image]:
    """Cached render plus thicken / blur / affine demos for one drawing."""
    base = load_render(drawing_id)
    if base is None:
        return {}
    rgb = base.convert("RGB")
    thick = rgb.filter(ImageFilter.MinFilter(3))
    blurred = thick.filter(ImageFilter.GaussianBlur(radius=0.55))
    affine = _affine_demo(blurred)
    return {
        "cached render": rgb.copy(),
        "thicken ink": thick.copy(),
        "thicken + blur": blurred.copy(),
        "thicken + blur + affine": affine.copy(),
    }
