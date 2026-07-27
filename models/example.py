"""example.py — runnable onboarding demo for the QYield inference bundle.

Run this first to confirm your environment is set up and to see the models in action:

    uv run python example.py            # (after `uv sync`)
    # or:  python example.py            # (after pip-installing the deps in pyproject.toml)

It uses images taken from the bundled K-shot support set itself as stand-in "query"
images (purely so this script is self-contained and needs no external data). For a REAL
evaluation you would pass genuinely held-out wafer maps — see INSTRUCTION.md. Because the
demo queries here are drawn from the support pool, treat the printed accuracy as a smoke
test that the pipeline runs correctly, NOT as a benchmark number (the real, verified
numbers are QConv4 ~81% / QResNet ~83% 3-way-5-shot on held-out NOVEL classes — see the
metrics table in INSTRUCTION.md).

What it demonstrates:
  1. Loading a model once (as you would at FastAPI startup).
  2. A default full-8-way prediction.
  3. A true few-shot episode restricted to NOVEL classes (n_way / k_shot / ways) — the
     regime the headline accuracy describes.
"""
from __future__ import annotations

import numpy as np

from constants import BASE_CLASSES, NOVEL_CLASSES
from load_model import QYieldModel, load_kset

BUNDLE_DIR = "."          # this script lives inside the bundle; adjust if you moved it
KSET = "kset_k10_s42.npz"


def demo(model_name: str):
    print(f"\n{'='*70}\n  {model_name}\n{'='*70}")
    model = QYieldModel(model_name, bundle_dir=BUNDLE_DIR)   # load ONCE (GPU if available)
    print(f"  loaded on device={model.device}; classes={model.classes}")

    # Pull a few sample images straight from the bundled K-set to use as demo queries.
    imgs, labels, classes = load_kset(f"{BUNDLE_DIR}/{KSET}")
    labels = np.asarray(labels)
    rng = np.random.default_rng(0)

    # ---- 1) default full 8-way prediction on one sample ----
    i = int(rng.integers(len(imgs)))
    r = model.predict_array(imgs[i])   # continuous [0,1] array -> passed as-is (correct fidelity)
    print(f"\n  [full 8-way]  true={labels[i]:9s} -> predicted={r['predicted_class']}")

    # ---- 2) true few-shot episode, NOVEL classes only (the benchmark regime) ----
    print(f"\n  [3-way 5-shot, NOVEL classes only — the regime the ~82% number describes]")
    correct = 0
    trials = 0
    novel_idx = np.where(np.isin(labels, NOVEL_CLASSES))[0]
    for i in rng.choice(novel_idx, size=8, replace=False):
        true = str(labels[i])
        # random 3-way episode from the 5 novel classes, guaranteed to include the true class
        for _ in range(20):
            ways = list(rng.choice(NOVEL_CLASSES, size=3, replace=False))
            if true in ways:
                break
        r = model.predict_array(imgs[i], ways=ways, k_shot=5, seed=int(rng.integers(1 << 30)))
        hit = r["predicted_class"] == true
        correct += hit
        trials += 1
        print(f"    true={true:9s} | 3-way={ways} -> {r['predicted_class']:9s} "
              f"[{'HIT ' if hit else 'miss'}]")
    print(f"    smoke-test hit rate: {correct}/{trials}  "
          f"(demo queries are from the support pool — not a benchmark number)")


if __name__ == "__main__":
    print("QYield bundle — onboarding demo")
    print(f"base classes (train-time):  {BASE_CLASSES}")
    print(f"novel classes (test-time):  {NOVEL_CLASSES}")
    for name in ("qconv4", "qresnet_ens"):
        demo(name)
    print("\nDone. See INSTRUCTION.md for the real API, FastAPI integration, and the")
    print("base/novel + input-fidelity notes.")
