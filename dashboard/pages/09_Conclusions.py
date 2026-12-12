"""Closing page: surprises, failures, future improvements, references."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from theme import apply_theme, banner, terminal_note, what_this_means, your_analysis  # noqa: E402

st.set_page_config(page_title="Conclusions", layout="wide")
apply_theme()
banner("CONCLUSIONS")
st.markdown("### What we take away")

terminal_note(
    "Diving into the conclusions of the project. We'll look at what surprised us,"
    " what failed, and future improvements."
)

st.markdown("#### What surprised us")

st.markdown(
    """
- **A picture model only pulled ahead after later ResNet layers were unfrozen.**
  A frozen photo head stayed near the majority baseline (accuracy 0.265, macro-F1 0.208
  against always-guess-animal accuracy 0.248). The scratch CNN tied character-only on
  macro-F1 (both 0.270) and lost on accuracy (0.357 vs 0.380). Unfreezing layer3/layer4,
  then layer2, is the run that reaches accuracy 0.499 and macro-F1 0.380. That last stage
  already has its best validation loss at epoch 1, so the extra block is a small polish
  on a network that is also memorizing fit drawings.
- **Character stayed close on short drawings and never took the lead.** The picture
  still beat character-only in every line-count bin, including the shortest: on 1–5
  lines the fine-tuned ResNet is accuracy 0.651 and character-only is 0.639. The
  picture winning that short bin wasn't too surprising, but we wer surprise how close it was and how 
  steep it fell instantly after the short bin.
- **The sure mistakes are label collisions.** A place that is mostly furniture, Santa
  labeled as an event, surfing read as nature. The drawing already sits with the guessed
  class, so the error looks like the label. This was a surprise because we expected the model to be more accurate on the locked test set.
- **Our experiment matched the ASCIIEval benchmark.** The combined model did worse than the image only model and the character only model. This was a surprise because we expected the 
combined model to be better than at least the character only model.
"""
)

st.markdown("---")
st.markdown("#### What failed")

st.markdown(
    """
- **Joining characters to ResNet embeddings made a worse classifier.** On the same locked
  test the combined head is accuracy 0.387 and macro-F1 0.151, with 10 groups at zero
  correct. That macro-F1 sits under both parents (ResNet 0.380, character-only 0.270).
  Per-class F1 fell on every group except activity and place, which were already zero,
  and the sure mistakes pile onto animal.
- **The 0.70 per-class bar stayed out of reach.** The best macro-F1 here is 0.380.
  Character-only scores zero on logo, monument, people, and place. Astrology's F1 of
  0.80 is two test drawings.
"""
)


st.markdown("---")
st.markdown("#### Future improvements")

st.markdown(
    """
1. **Collect and label more drawings for thin groups** — food, logo, astrology, monument,
   symbols — so rare-class F1 is estimable instead of a coin flip on 2–7 test rows.
2. **Clean ASCIITune weak labels** — only ~354 Eval concepts mapped; ~2,070 Tune concepts
   were skipped. Map more of them carefully, or drop noisy gallery slugs (`text`,
   `fontset`, `misc3`). Resolve conflicts beyond majority vote (`apple` as food vs logo;
   `mouse` as animal vs electronics).
3. **Near-duplicate detection** across Eval and Tune (same subject, different layout) so
   augmentation does not silently leak near-copies into the test story.
4. **Separate out more generic labels** — event, place, and activity are not
   specific to one subject. They are broad enough to fit several classes, which
   muddies the task.
5. **More data** to balance out classes. While stylized ASCII art is hard to collect/generate. Programs that turn
   ordinary images into ASCII can add training rows.
6. **More fine-tuning** — most of the tuning time went to ResNet. The
   character-only and combined models got less of it. We doubt those two will
   move much, but they are worth another pass.
"""
)


st.markdown("---")
st.markdown("#### References")
st.markdown(
    """
- Jiang et al. *ArtPrompt: ASCII Art-based Jailbreak Attacks against Aligned LLMs.*
  [arXiv:2402.11753](https://arxiv.org/abs/2402.11753)
- Jia et al. *ASCIIEval: Benchmarking Models' Visual Perception in Text Strings via ASCII Art.*
  [arXiv:2410.01733](https://arxiv.org/abs/2410.01733);
  dataset: [huggingface.co/datasets/ASCIIEval/ASCIIEval](https://huggingface.co/datasets/ASCIIEval/ASCIIEval)
- *ASCIIBench: Evaluating Language-Model-Based Understanding of Visually-Oriented Text.*
  [arXiv:2512.04125](https://arxiv.org/abs/2512.04125)
"""
)


