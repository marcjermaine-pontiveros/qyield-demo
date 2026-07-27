# QYield: Demo

Demo app for our pitch at SEA Quantathon 2026.

## About QYield

![Demo Application](demo.png)

Semiconductor fabs see new wafer defect patterns long before they have enough labelled
examples to retrain a classifier. QYield is a few-shot triage model for that gap: given a
handful of labelled examples of a defect type it has **never trained on**, it classifies new
wafer maps against them.

The demo runs one episode at a time on WM-811K wafer maps. Each episode draws a query wafer
from the five *novel* defect classes are held out of training entirely, and builds a support
set of `k` labelled examples per class, plus a no-defect reference wafer so you can read how
abnormal the query is. The model embeds everything, forms a prototype per class, and picks the
nearest one. Two backbones are available: **QConv4** (Conv4 + photonic head) and
**QResNet-ensemble** (3× SSL ResNet50 + photonic head).

Because a nearest-prototype classifier has no "none of the above", the demo also flags a query
as *unrecognised* when its nearest prototype is unusually far away, and lets you simulate a
genuinely new defect type by dropping the true class from the support set.

**Running it.** `pip install -r requirements.txt`, then `streamlit run app.py`. The `models/`
inference bundle (~277 MB of checkpoints and support data) is committed to this repo, so a
clone is all you need.
