"""QYield — rare-defect triage demo.

Run:  streamlit run mvp/app.py

One story: five labelled examples of a defect type the model never trained on, and it gets it
right. Episodes are always drawn from the NOVEL (held-out) classes, which is the only regime the
reported 81-83% accuracy describes.
"""
from __future__ import annotations

import numpy as np
import streamlit as st

from qyield import (CLASS_DESCRIPTIONS, DEFAULT_THRESHOLD, MODELS, NONE_CLASS,
                    NOVEL_CLASSES, NOVELTY_THRESHOLDS, actual_support, get_kset, get_model,
                    sample_episode, wafer_rgb)

st.set_page_config(page_title="QYield | Rare-defect triage", page_icon="◎", layout="wide")

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Hanken+Grotesk:wght@400;500;600;700&family=Spline+Sans+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0d1016; --bg-2:#161b24; --ink:#f3f5f8; --ink-2:#aeb6c2; --ink-3:#7e8694;
    --hair:rgba(255,255,255,.09); --quantum:#0aa89a; --quantum-dk:#0b6f66;
    --defect:#ef4d68; --amber:#e0a449; --graphite:#6b7686;
  }
  .stApp { background:var(--bg); }
  .stApp, .stApp p, .stApp span, .stApp label, .stApp div, .stApp li {
    color:var(--ink) !important; font-family:'Hanken Grotesk',sans-serif;
  }
  .stApp h1, .stApp h2, .stApp h3 { color:#ffffff !important; font-weight:700; letter-spacing:-.01em; }
  .stApp h1 { font-family:'Fraunces',serif; font-weight:500; }
  /* sidebar sits as a darker panel off the bg */
  section[data-testid="stSidebar"] { background:#0a0d12; border-right:1px solid var(--hair); }
  section[data-testid="stSidebar"] .stMarkdown p { color:var(--ink-2) !important; }
  .mono { font-family:'Spline Sans Mono',ui-monospace,monospace; font-variant-numeric:tabular-nums; }
  .kick { font-family:'Spline Sans Mono',monospace; font-size:11px; letter-spacing:.22em;
          text-transform:uppercase; color:var(--quantum); font-weight:600; }
  .card { background:var(--bg-2); border:1px solid var(--hair); border-radius:10px; padding:14px 18px; }
  .hit  { color:var(--quantum); font-weight:600; font-family:'Spline Sans Mono',monospace;
          font-size:13px; letter-spacing:.08em; text-transform:uppercase; }
  .miss { color:var(--defect); font-weight:600; font-family:'Spline Sans Mono',monospace;
          font-size:13px; letter-spacing:.08em; text-transform:uppercase; }
  .unk  { color:var(--amber); font-weight:600; font-family:'Fraunces',serif;
          font-size:40px; line-height:1.05; letter-spacing:-.02em; }
  .dim  { color:var(--ink-2); font-size:13px; line-height:1.5; }
  .badge{ display:inline-block; border:1px solid var(--quantum); color:var(--quantum);
          border-radius:100px; padding:4px 12px; font-family:'Spline Sans Mono',monospace;
          font-size:11px; letter-spacing:.14em; text-transform:uppercase; font-weight:600;
          background:rgba(10,168,154,.08); }
  .prednum { font-family:'Fraunces',serif; font-weight:500; letter-spacing:-.02em;
             font-size:56px; line-height:1.0; color:#ffffff; }
  .rankrow { font-family:'Spline Sans Mono',monospace; font-size:14px; padding:3px 0;
             color:var(--ink); }
  .rankrow.dim { color:var(--ink-3); }
  hr { border:none; border-top:1px solid var(--hair); margin:8px 0; }
  .wafer-tile { background:#07090d; border-radius:8px; padding:6px;
                border:1px solid rgba(255,255,255,.05); }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="kick">Configuration</div>', unsafe_allow_html=True)
    model_name = st.selectbox("Model", list(MODELS), format_func=lambda k: k,
                              help="\n".join(f"{k}: {v}" for k, v in MODELS.items()))
    st.caption(MODELS[model_name])
    n_way = st.slider("Defect classes per episode", 2, 5, 3)
    k_shot = st.slider("Shots (labelled examples per class)", 1, 10, 5)
    st.caption(f"Every episode adds **1 no-defect reference** → {n_way}+1-way. "
               "Lets you read how abnormal each query is vs a normal wafer.")
    st.divider()
    st.markdown('<div class="kick">Novelty flag</div>', unsafe_allow_html=True)
    thr_name = st.selectbox("Sensitivity", list(NOVELTY_THRESHOLDS), index=1)
    cut, recall, fpr = NOVELTY_THRESHOLDS[thr_name]
    # st.caption(f"Flags **unrecognised** when the nearest prototype is further than **{cut}**. "
            #    f"On our measurements that catches ~{recall}% of genuinely new defect types "
            #    f"at ~{fpr}% false alarms (AUROC 79). Demo heuristic, not a validated detector.")
    open_set = st.toggle("Simulate a NEW defect type", value=False,
                         help="Drops the query's true class from the support set, so no class in "
                              "the episode can be correct. The only honest answer is 'unrecognised'.")
    st.divider()
    # st.markdown('<div class="kick">The regime</div>', unsafe_allow_html=True)
    # st.caption(
        # "Episodes are drawn only from the 5 **novel** classes — held out entirely during "
        # "training. Reported accuracy: QConv4 ~81%, QResNet-ens ~83% at 3-way 5-shot. "
        # "One episode is a single sample, not the 100-episode average, so expect variance."
    # )

imgs, labels, classes = get_kset()

# ---------------------------------------------------------------- episode state
if "ep" not in st.session_state:
    st.session_state.ep = 0


def new_episode():
    st.session_state.ep += 1


st.markdown('<div class="kick">QYield — rare-defect triage</div>', unsafe_allow_html=True)
c1, c2 = st.columns([3, 1])
with c1:
    st.markdown("# Rare-defect triage from five examples")
with c2:
    st.button("New episode", on_click=new_episode, width='stretch')

rng = np.random.default_rng(1000 + st.session_state.ep)

# query: always a novel-class wafer
novel_rows = np.where(np.isin(labels, NOVEL_CLASSES))[0]
qi = int(rng.choice(novel_rows))
true_class = str(labels[qi])
# K+1: the n_way novel defect classes PLUS a fixed no-defect reference class.
defect_ways = sample_episode(rng, true_class, n_way=n_way, open_set=open_set)
ways = defect_ways + [NONE_CLASS]

# ---------------------------------------------------------------- predict
with st.spinner(f"loading {model_name} and running episode…"):
    model = get_model(model_name)
    seed = int(rng.integers(1 << 30))
    res = model.predict_array(imgs[qi], ways=ways, k_shot=k_shot, seed=seed)
# the support rows the model actually used (replayed from the same seed)
sup = actual_support(model, ways, k_shot, seed)

pred = str(res["predicted_class"])
nearest = min(float(d) for _, d in res["ranking"])
unrecognised = nearest > cut
correct = (pred == true_class) and not open_set
# how abnormal is this query vs a normal wafer? (None is the K+1 reference class)
none_dist = next((float(d) for cls, d in res["ranking"] if str(cls) == NONE_CLASS), None)

# ---------------------------------------------------------------- layout
left, mid, right = st.columns([1.1, 2.2, 1.3], gap="large")

with left:
    st.markdown('<div class="kick">Query wafer</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="wafer-tile">', unsafe_allow_html=True)
    st.image(wafer_rgb(imgs[qi]), width='stretch')
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="dim">held-out sample · row {qi}</div>', unsafe_allow_html=True)

with mid:
    st.markdown(f'<div class="kick">Support set — {n_way}+1-way, {k_shot}-shot</div>',
                unsafe_allow_html=True)
    st.markdown('<span class="badge">never seen in training</span>', unsafe_allow_html=True)
    st.write("")
    sup_imgs = model.support_imgs_224     # defect shots + None reference live in one pool
    for c in ways:
        if c == NONE_CLASS:
            label_html = (f'<span class="kick" style="color:var(--graphite)">'
                          f'no-defect reference</span>')
        else:
            label_html = f"**{c}** &nbsp;<span class='dim'>{CLASS_DESCRIPTIONS.get(c,'')}</span>"
        st.markdown(label_html, unsafe_allow_html=True)
        cols = st.columns(max(k_shot, 1))
        for col, si in zip(cols, sup[c]):
            with col:
                st.markdown('<div class="wafer-tile">', unsafe_allow_html=True)
                st.image(wafer_rgb(sup_imgs[si]), width='stretch')
                st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="kick">Prediction</div>', unsafe_allow_html=True)
    if unrecognised:
        st.markdown('<div class="unk">Unrecognised</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="dim">nearest prototype is {nearest:.1f} away '
                    f'(flag above {cut}) — nothing in this episode explains this wafer.<br>'
                    f'Closest guess would have been <b>{pred}</b>.</div>',
                    unsafe_allow_html=True)
        if open_set:
            st.markdown('<div class="hit">correctly refused — true class not in support</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="miss">false alarm — {true_class} was in the support set</div>',
                        unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="prednum">{pred}</div>', unsafe_allow_html=True)
        if open_set:
            st.markdown(f'<div class="miss">missed a new type — true class ({true_class}) '
                        f'was not in the support set, but it answered anyway</div>',
                        unsafe_allow_html=True)
        elif correct:
            st.markdown('<div class="hit">correct</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="miss">actual: {true_class}</div>', unsafe_allow_html=True)
    st.write("")
    # abnormality reading vs the no-defect reference
    if none_dist is not None:
        st.markdown('<div class="kick">Distance from no-defect</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="mono" style="font-size:30px;color:#ffffff;">{none_dist:.2f}</div>'
            f'<div class="dim">how far this query sits from a normal wafer in the '
            f'embedding space. Larger = more abnormal.</div>',
            unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="kick">Distance to each prototype</div>', unsafe_allow_html=True)
    st.caption("lower = closer. Raw Euclidean distance, not a confidence score.")
    for cls, dist in res["ranking"]:
        c = str(cls)
        is_none = c == NONE_CLASS
        is_pred = c == pred
        mark = "●" if is_pred else ("□" if is_none else "○")
        if is_none:
            cls_rank = "rankrow"
            name = "no-defect"
        elif is_pred:
            cls_rank = "rankrow"
            name = c
        else:
            cls_rank = "rankrow dim"
            name = c
        far = " · far" if float(dist) > cut else ""
        st.markdown(f'<div class="{cls_rank}">{mark} &nbsp;{name:<11s} {float(dist):.2f}{far}</div>',
                    unsafe_allow_html=True)

st.divider()
st.caption(
    f"Model: {model_name} · distributed photonic head, MerLin/Perceval simulation — no hardware. "
    "Prototypes are computed fresh from the bundled K-shot support set each episode. "
    "The no-defect reference is real WM-811K defect-free wafers held out of training; the model "
    "was trained on 8 defect classes only, so its distance is a readout, not a trained capability. "
    "This demo shows few-shot triage of defect types held out of training; it does not "
    "demonstrate a fab-yield improvement."
)
