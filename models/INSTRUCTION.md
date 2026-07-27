# QYield models — INSTRUCTION.md

Two SOTA-tier quantum wafer-defect classifiers, ready to run as inference in another
FastAPI (or any Python) service. Everything needed is in this zip — no need to check out
the source research repo.

## Contents

| file | what it is |
|---|---|
| `load_model.py` | Self-contained inference module. `from load_model import QYieldModel`. |
| `example.py` | Runnable onboarding demo — run it first to confirm setup and see both models predict (full-8-way + a novel-class few-shot episode). |
| `constants.py` | Editable config: class names/descriptions, die-state legend, preprocessing constants. Edit this, not `load_model.py`'s internals, to tune class descriptions etc. |
| `pyproject.toml` | Minimal, pinned dependency list for this bundle only (not the full research repo). See "Install" below. |
| `qconv4.pt` | **QConv4** checkpoint — quantum head on a Conv4 backbone, 224px input. |
| `qresnet_ens.pt` | **★ QResNet** (top-3 SSL ensemble) checkpoint — beats CNN-SOTA (83.64 vs 82.61 baseline). |
| `kset_k10_s42.npz` + `kset_k10_s42_manifest.json` | Curated K-shot support set (10 shots × 8 defect classes, 80 images) + a human-readable manifest describing it. Required by both models — see "Why a support set?" below. |
| `ssl_stem_simclr_jet_ep60_s42.pt` | SimCLR-pretrained ResNet50 backbone — required by `qresnet_ens.pt` only. |
| `ssl2_stem_barlow_jet_ep60_s42.pt` | Barlow Twins-pretrained ResNet50 backbone — required by `qresnet_ens.pt` only. |
| `ssl2_stem_vicreg_jet_ep60_s42.pt` | VICReg-pretrained ResNet50 backbone — required by `qresnet_ens.pt` only. |

`qconv4.pt` only needs itself + the K-set. `qresnet_ens.pt` needs itself + the K-set + all
3 SSL stem files (its embedding is a concatenation of all 3 SSL backbones' features — this
is exactly what makes it beat the CNN-SOTA bar, see "Which model should I use?" below).

## Which model should I use?

- **`qresnet_ens`** (referred to as **QResNet** below) — the actual SOTA-beating model.
  Accuracy-verified: 6-seed aggregate 83.64±1.09 on the episodic 3-way/5-shot protocol, vs
  the CNN baseline's 82.61±0.96 and this project's own reported 83.04. Slower per-request
  (3× ResNet50 forward passes) and a much bigger checkpoint (~283 MB with the SSL stems vs
  ~0.6 MB for QConv4).
- **`qconv4`** — a smaller, faster, purely-from-scratch model (a Conv4 backbone + the
  photonic head, no SSL/ResNet50 dependency). Verified aggregate 82.83±0.81, which is
  *below* the CNN-SOTA bar (its own research value is that the quantum head beats a
  matched classical control by +5.8, not that it's globally SOTA). Use this if a small,
  fast, low-dependency model is preferable to the highest raw accuracy.

If you only need one model in production, `qresnet_ens` is the one to point to for the
"beats CNN SOTA" claim; `qconv4` is the lighter-weight option.

## Accuracy metrics (episodic few-shot protocol — see "Honesty notes" for what this means)

All figures are **accuracy % on the WM-811K wafer-defect few-shot benchmark**, mean over
6 seeds where available. "3w5s" = 3-way 5-shot, "3w10s" = 3-way 10-shot, "5w5s" = 5-way
5-shot (pass `n_way=`/`k_shot=` to `predict()` — see below — to run this exact regime).

| model | backbone | 3w5s | 3w10s | 5w5s |
|---|---|---|---|---|
| ProtoNet-Conv4 (baseline) | Conv4 | 78.40 ± 0.95 | 80.40 ± 0.89 | 76.23 ± 0.31 |
| ProtoNet-ResNet50 (baseline, "CNN SOTA" bar) | ResNet50 | 82.61 ± 0.96 | 82.95 ± 0.62 | 76.04 ± 0.97 |
| **QConv4** (`qconv4.pt`) | Conv4 + photonic head | 81.20 ± 1.10 | 83.73 | 67.82 |
| **★ QResNet** (`qresnet_ens.pt`, top-3 SSL ensemble) | ResNet50 + photonic head | **83.04** (design 83.20±1.46 / fresh 82.88±1.58) | 84.20 | 70.80 |

Reading: **QResNet is the only model here that beats the ProtoNet-ResNet50 CNN-SOTA bar**
at 3w5s (83.04 > 82.61) and 3w10s (84.20 > 82.95); its matched classical-head control (not
shown above) stays at 81.66 — below the bar — confirming the photonic head, not just more
data/features, is what crosses it. QConv4 ties the plain Conv4 baseline (81.20 ≈ 81.17,
not shown) rather than beating the ResNet50 bar; its own research value is that its
photonic head beats a parameter-matched classical control by +5.8 points, isolating the
circuit itself as the cause (a cleaner scientific result, not a SOTA claim). Both quantum
models underperform on the 5w5s regime specifically (harder task, more classes) relative
to the ResNet50 baseline — a known limitation, not fixed by this bundle.

The checkpoints in this bundle were themselves independently re-run and accuracy-verified
against these exact figures (6-seed aggregate within/above the reported confidence
intervals) before being included here — not simply copied from a report.

## Why a support set?

Both models are **few-shot ProtoNet classifiers** — there is no fixed softmax head.
Classification = nearest-Euclidean-prototype distance to a K-shot **support set**, computed
FRESH every time `QYieldModel` is constructed (not baked into the checkpoint). This is the
genuine few-shot protocol the reported accuracy figures use — not a shortcut with baked-in
fixed prototypes.

## Install (pinned versions — match what these checkpoints were trained/verified with)

A minimal `pyproject.toml` is included in this bundle with exactly the dependencies
`load_model.py` needs (no training/dataset/report tooling from the source research repo).

**Using [`uv`](https://docs.astral.sh/uv/) (recommended — fast, reproducible):**
```bash
cd /path/to/this/unzipped/folder
uv sync              # creates .venv, installs everything pinned in pyproject.toml
uv run python -c "from load_model import QYieldModel; print('OK')"
```
To use this bundle's code from a *different* project's `uv` environment (e.g. your
FastAPI app's own `pyproject.toml`) instead of a standalone venv here, add the same
pinned dependencies to your app's `pyproject.toml` and either `uv add` this folder as
a local path dependency, or simply copy `load_model.py` + `constants.py` next to your
app code and put the checkpoints wherever you pass as `bundle_dir`.

**Using plain `pip`:**
```bash
pip install torch==2.7.1 torchvision==0.22.1 numpy matplotlib pillow
pip install merlinquantum==0.4.0 perceval-quandela==1.2.3
```
(Confirmed pip package names, matching this project's own pinned versions: `merlinquantum`
for MerLin, `perceval-quandela` for Perceval — both are small, ~2-4 MB each, used only to
build the fixed beamsplitter-mesh circuit at model-construction time, not at every
inference call.)

**Python version:** `>=3.11,<3.13` (verified against 3.12; matches the source research
repo's own pin).

**GPU vs CPU:** `QYieldModel` auto-selects `cuda` if available, else falls back to CPU
(both models are small enough to run comfortably on CPU for single-image inference). The
default PyPI `torch`/`torchvision` wheels are CPU-only-safe but may lack kernels for very
new GPU architectures — if `uv sync`/`pip install` gives you a `torch` build that raises
`CUDA error: no kernel image is available for execution on the device` at inference time,
either force `QYieldModel(..., device="cpu")`, or install the matching CUDA build for your
GPU/driver from https://pytorch.org (e.g. the `cu128` index for recent NVIDIA cards).

## Quick start

**Fastest way to confirm everything works:** run the bundled demo —
```bash
uv run python example.py        # (after `uv sync`)  — loads both models, runs sample predictions
```

Then, in your own code:

```python
from load_model import QYieldModel

model = QYieldModel("qresnet_ens", bundle_dir="/path/to/this/unzipped/folder")
result = model.predict("/path/to/query_wafer.npy")
print(result)
# {'predicted_class': 'Center', 'ranking': [('Center', 15.27), ...], 'episode_classes': [...]}
```

- **Load `QYieldModel` ONCE** (e.g. at FastAPI startup) — construction rebuilds the model
  architecture, loads weights, and embeds the 80-image K-set (a few seconds on CPU, less
  on GPU). Reuse the same instance across requests; don't reconstruct it per-request.
- `bundle_dir` is wherever you unzipped this file (or pass explicit `ckpt_path`/`kset_path`
  if you've relocated files individually).

### Query image format
`predict(path)` accepts:
- **`.npy`** (recommended) — a raw wafer map, integer array with values in `{0, 1, 2}`.
  See `constants.py`'s `DIE_STATE_LEGEND` for exactly what 0/1/2 mean (blank / good die /
  defective die) — this is a PER-DIE pixel value, distinct from the overall defect CLASS
  label (e.g. "Scratch") that describes the whole wafer's pattern.
- `.png` / `.jpg` — a grayscale image, best-effort (not the canonical format; only use
  this if you don't have the raw `{0,1,2}` array).

> ⚠️ **Input-fidelity gotcha (matters for accuracy).** Supply the wafer map at its
> **native resolution** as raw `{0,1,2}` die states. `load_query_image` bilinearly resizes
> it to 224×224, producing the *continuous* [0,1] pixels the model was trained on. Do **NOT**
> pre-resize to 224 and then re-quantize back to integer `{0,1,2}` — that snaps the
> continuous interpolated values to `{0, 0.5, 1.0}`, destroys information, and measurably
> degrades accuracy (we observed a drop from ~85% to ~45% from exactly this mistake). If you
> already have a continuous, resized `[0,1]` float array in memory, pass it straight to
> `predict_array()` (it uses float values as-is) rather than round-tripping through `uint8`.

### In-memory arrays (no temp file needed — recommended for a FastAPI upload endpoint)
```python
result = model.predict_array(wafer_map_2d_numpy_array)  # raw {0,1,2} ints (native res) OR continuous [0,1] float
```

### Running a true few-shot episode (n_way / k_shot / ways)
By default, `predict()`/`predict_array()` classify against **all 8 bundled classes**, using
**every** bundled support shot (a fixed, deterministic 8-way classifier). To instead
reproduce the exact episodic regime the accuracy table above describes, pass `n_way`
and/or `k_shot`:

```python
# 3-way 5-shot episode (matches the "3w5s" column above): 3 RANDOMLY chosen classes,
# 5 RANDOMLY chosen support shots per class (subsampled from the bundled 10/class).
result = model.predict("query.npy", n_way=3, k_shot=5, seed=42)

# 3-way 10-shot ("3w10s"): uses all 10 bundled shots per class (k_shot omitted = use all available)
result = model.predict("query.npy", n_way=3, k_shot=10, seed=42)

# 5-way 5-shot ("5w5s")
result = model.predict("query.npy", n_way=5, k_shot=5, seed=42)

# Explicit classes instead of a random subset (e.g. you know which defects are plausible
# for this wafer and want to compare against exactly those):
result = model.predict("query.npy", ways=["Center", "Scratch", "Donut"], k_shot=5)
```
Parameters:
- `n_way` — how many classes to compare against, randomly sampled from the 8 available
  (ignored if `ways` is given).
- `k_shot` — how many support shots per class to use, randomly subsampled from the bundle
  (must be ≤ 10, the bundle's shots/class). Omit to use every bundled shot for the selected
  classes.
- `ways` — explicit list of class names instead of a random `n_way` subset.
- `seed` — RNG seed for reproducible random class/shot subsampling.

The response includes `"episode_classes"`, listing exactly which classes were compared
against for that call — useful when `n_way`/`ways` subsampled the full 8.

## FastAPI integration example

```python
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from load_model import QYieldModel

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # load once at startup, not per-request
    models["qresnet_ens"] = QYieldModel("qresnet_ens", bundle_dir="/opt/qyield_models")
    yield
    models.clear()

app = FastAPI(lifespan=lifespan)

@app.post("/predict")
async def predict(file: UploadFile = File(...), n_way: int | None = None, k_shot: int | None = None):
    if not file.filename.endswith(".npy"):
        raise HTTPException(400, "expected a .npy raw wafer map ({0,1,2} ints)")
    contents = await file.read()
    import io
    wafer_map = np.load(io.BytesIO(contents))
    result = models["qresnet_ens"].predict_array(wafer_map, n_way=n_way, k_shot=k_shot)
    return {"predicted_class": result["predicted_class"],
            "episode_classes": result["episode_classes"],
            "ranking": [{"class": c, "distance": d} for c, d in result["ranking"]]}
```

**Security note:** the example above accepts arbitrary uploaded `.npy` files, which
`numpy.load` deserializes — this is generally safe for plain arrays (no `allow_pickle`
is set, so pickle-based code execution is not enabled), but validate `file.filename`,
enforce a max upload size, and consider auth/rate-limiting before exposing this endpoint
publicly. This example has no authentication — add one before deploying beyond a trusted
internal network.

## Base vs novel classes — the actual few-shot story (important for the pitch)

The 8 defect classes split into two groups, and this split is the whole point of the
benchmark:

- **Base classes (3): `Center`, `Edge-Ring`, `Edge-Loc`** — used to **meta-train** the
  photonic head. The model saw many examples of these during training.
- **Novel classes (5): `Donut`, `Loc`, `Near-full`, `Random`, `Scratch`** — **held out
  entirely during training**. The model never learned these defect types.

**The headline accuracy numbers (81-84%) are measured ONLY on the 5 novel classes.**
Each reported "3-way 5-shot" episode randomly picks 3 of the 5 *novel* classes, shows the
model just 5 labeled examples per class, and asks it to classify new wafers of those types.
So the pitch is: *the quantum model correctly identifies rare/novel defect types it never
trained on, from only a handful of labeled examples* — exactly the long-tail problem
classical detectors miss. Base classes are the "training vocabulary"; novel classes are
the "can it generalize to new defects?" test.

Practical implications for a demo/prototype:
- To reproduce the reported ~82% and tell the real story, **draw demo queries from the 5
  novel classes and pass `ways=`/`n_way=` restricted to novel classes** (see the K-set
  manifest for which images are novel — each class entry is tagged `base` or `novel`).
- The bundled K-set covers **all 8** classes so the tool *can* also classify base-class
  wafers, but mixing base + novel in one episode is a different regime than the benchmark
  and is not what the 82% figure describes — don't quote the headline number for it.

## What this predicts (8 classes)
`Center`, `Edge-Ring`, `Edge-Loc` (base classes) and `Donut`, `Loc`, `Near-full`,
`Random`, `Scratch` (novel classes) — the 8 real single-defect classes from WM-811K.
See `constants.py`'s `CLASS_DESCRIPTIONS` for a one-line description of each, and the
K-set manifest (`kset_k10_s42_manifest.json`) for the base/novel tag + example die-state
breakdown of each.

## Honesty notes — what these numbers do and don't mean

**These models are few-shot ProtoNet classifiers, not fixed-softmax classifiers.**
There is no trained N-way output layer. Every prediction works by embedding the query
image and finding the nearest class **prototype** (mean embedding) among the bundled
K-shot support set (`kset_k10_s42.npz`). This is the genuine few-shot protocol these
models were trained and accuracy-verified with — not a shortcut.

**The accuracy figures in the metrics table above describe a 3-way/5-shot (or 3-way/10-shot,
5-way/5-shot) EPISODIC protocol** — i.e., at evaluation time, only 3–5 of the 8 classes are
in play at once, with a freshly resampled support set per episode. **By default**,
`predict()`/`predict_array()` instead perform a **fixed 8-way classification** against the
whole bundled K-set — a different (in some ways harder, in some ways easier) task than the
episodic benchmark. **Pass `n_way`/`k_shot` (see above) to run the literal episodic regime**
the metrics table describes — but note that a single call is still one sampled episode, not
the full 100-episode/6-seed average the table's numbers represent; expect call-to-call
variance, especially at low `k_shot`.

**Both checkpoints were accuracy-verified** against this project's documented results
before being included here (6-seed aggregate accuracy checked against the reported
mean±CI, using the exact same training config).

**Custom K-sets (user-uploaded, in-app labeling) are a planned but NOT-yet-implemented
feature.** This zip ships only the fixed, pre-labeled 10-shot K-set described above.
