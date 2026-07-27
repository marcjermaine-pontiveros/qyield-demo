"""Thin cached wrapper over Tam's inference bundle (mvp/models/).

Keeps all the bundle-specific awkwardness in one place:
- sys.path juggling so `load_model` / `constants` import
- st.cache_resource on the model (7.4s load — without caching every widget click reloads it)
- episode sampling restricted to NOVEL classes, which is the regime the 81-83% numbers describe
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

BUNDLE = Path(__file__).parent / "models"
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))

from constants import BASE_CLASSES, CLASS_DESCRIPTIONS, NOVEL_CLASSES  # noqa: E402
from load_model import (QYieldModel, _select_episode_classes, _select_shots,  # noqa: E402
                        load_kset)

KSET = "kset_k10_s42.npz"
NONE_REF = "none_reference.npz"   # real defect-free ('none') wafers from WM-811K
NONE_CLASS = "None (no defect)"   # the K+1 normal reference class, always present
MODELS = {
    "qconv4": "QConv4 — Conv4 + photonic head (fast, 588 KB)",
    "qresnet_ens": "QResNet-ensemble — 3x SSL ResNet50 + photonic head (283 MB, slow to load)",
}

# --- novelty ("is this a defect type I've never seen?") -----------------------------------
# A nearest-prototype classifier is forced to pick a class — it has no "none of the above".
# The signal for an unseen defect type is the DISTANCE, not the prediction: if the query is far
# from every prototype, nothing in the episode explains it.
#
# Thresholds measured empirically (qconv4, 200 episodes, half closed-set / half open-set where
# the query's true class was deliberately excluded from the support set):
#     known defect   nearest d = 15.9 +/- 3.7
#     NEW defect     nearest d = 19.5 +/- 2.2
#     AUROC(nearest-distance) = 79.0   |   AUROC(margin) = 62.6  -> use distance, not margin
#
# DEMO HEURISTIC, NOT A VALIDATED DETECTOR. One model, one seed set, queries drawn from the
# support pool. The repo's own open-set work (rep-03_03) found AUROC ~0.52 for a genuine-QCNN
# front-end and an unconfirmed hybrid lean, so do not present this as a proven capability.
NOVELTY_THRESHOLDS = {          # percentile of the known-defect distribution -> (cut, recall, FPR)
    "conservative (p90)": (20.1, 41, 10),
    "balanced (p80)":     (19.4, 50, 20),
    "sensitive (p70)":    (18.5, 66, 30),
}
DEFAULT_THRESHOLD = "balanced (p80)"


@st.cache_resource(show_spinner=False)
def get_model(name: str) -> QYieldModel:
    """Load a checkpoint once per session. Cached across reruns.

    After loading, augments the support pool with a fixed set of real defect-free
    ('none') wafers as the NONE_CLASS normal reference, so every episode can be run
    K+1 (the +1 being the no-defect class) to show how abnormal each query is.
    These wafers were never in training either — the model only saw 8 defect
    classes — so None is an out-of-training-distribution reference, used to READ a
    distance, not as a class the model was taught to recognise.
    """
    import torch
    model = QYieldModel(name, bundle_dir=str(BUNDLE))
    ref = BUNDLE / NONE_REF
    if not ref.exists():
        return model  # graceful: no reference set bundled -> no K+1 class
    d = np.load(ref)
    none_imgs = d["images_224"].astype(np.float32)        # (N,224,224)
    with torch.no_grad():
        none_emb = model._embed(none_imgs)                # (N, D)
    # append the None reference to the support pool so _resolve_protos treats it
    # like any other class when it appears in `ways`.
    model.support_imgs_224 = np.concatenate([model.support_imgs_224, none_imgs], axis=0)
    model.support_emb = torch.cat([model.support_emb, none_emb], dim=0)
    model.support_labels = list(model.support_labels) + [NONE_CLASS] * len(none_imgs)
    model.support_labels_arr = np.asarray(model.support_labels)
    model.classes = list(model.classes) + [NONE_CLASS]
    return model


@st.cache_data(show_spinner=False)
def get_none_reference() -> np.ndarray:
    """The defect-free reference images (for display in the support set)."""
    ref = BUNDLE / NONE_REF
    if not ref.exists():
        return np.empty((0, 224, 224), dtype=np.float32)
    return np.load(ref)["images_224"].astype(np.float32)


@st.cache_data(show_spinner=False)
def get_kset() -> tuple[np.ndarray, np.ndarray, list[str]]:
    imgs, labels, classes = load_kset(str(BUNDLE / KSET))
    return imgs, np.asarray([str(x) for x in labels]), [str(c) for c in classes]


def sample_episode(rng: np.random.Generator, true_class: str, n_way: int = 3,
                   open_set: bool = False) -> list[str]:
    """n_way novel classes for this episode.

    Restricted to NOVEL classes on purpose: those were held out of training entirely, and the
    reported accuracy only describes episodes drawn from them.

    open_set=False -> the query's true class IS in the support set (the benchmark regime).
    open_set=True  -> the true class is deliberately EXCLUDED, simulating a defect type the
                      model has no examples of at all. Nothing in the episode can be correct;
                      the only honest answer is "unrecognised".
    """
    others = [c for c in NOVEL_CLASSES if c != true_class]
    if open_set:
        return [str(w) for w in rng.choice(others, size=min(n_way, len(others)), replace=False)]
    picked = list(rng.choice(others, size=min(n_way - 1, len(others)), replace=False))
    ways = picked + [true_class]
    rng.shuffle(ways)
    return [str(w) for w in ways]


def actual_support(model: QYieldModel, ways: list[str], k_shot: int,
                   seed: int) -> dict[str, list[int]]:
    """The support rows the model ACTUALLY used for this episode.

    predict_array() resolves its own support set internally from `seed`, so displaying a
    separately-sampled set would show the user something the model never saw. This replays the
    bundle's own selection with the same seed so the screen matches the computation.
    """
    rng = np.random.default_rng(seed)
    classes = _select_episode_classes(model.classes, None, ways, rng)
    shots = _select_shots(model.support_labels_arr, classes, k_shot, rng)
    labs = model.support_labels_arr
    return {str(c): [int(i) for i in shots if str(labs[i]) == str(c)] for c in classes}


def wafer_rgb(img: np.ndarray) -> np.ndarray:
    """Render a [0,1] wafer map as RGB for display. Background dark, pass die muted, fail die rose.

    The bundle's images are continuous [0,1] after resize, so we threshold for display only —
    the model always receives the original continuous array, never this rendering.
    """
    bg = np.array([0.043, 0.059, 0.102])
    die = np.array([0.165, 0.200, 0.275])
    fail = np.array([1.000, 0.329, 0.439])
    out = np.zeros((*img.shape, 3), np.float32)
    out[:] = bg
    out[img > 0.15] = die
    out[img > 0.65] = fail
    return out


__all__ = ["BASE_CLASSES", "NOVEL_CLASSES", "CLASS_DESCRIPTIONS", "MODELS",
           "NOVELTY_THRESHOLDS", "DEFAULT_THRESHOLD", "NONE_CLASS",
           "get_model", "get_kset", "get_none_reference", "sample_episode", "actual_support",
           "wafer_rgb"]
