"""FedHealth — Streamlit app for federated heart-disease risk prediction.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Make the local package importable when run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fedhealth as fh  # noqa: E402

# --------------------------------------------------------------------------- #
# Page config + theme
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="FedHealth · Federated Risk Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palette — clinical editorial: deep pine, warm coral, soft cream.
INK = "#1f2d2b"
PINE = "#0f4c44"
PINE_SOFT = "#2a6b60"
CORAL = "#e8654f"
GOLD = "#d9a441"
CREAM = "#faf7f2"
LINE = "#e4ddd0"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700&family=Newsreader:ital@0;1&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    html, body, [class*="css"]  { font-family: 'IBM Plex Sans', sans-serif; }
    .stApp { background: #faf7f2; }

    /* Hide default Streamlit chrome for a cleaner look */
    #MainMenu, footer, header { visibility: hidden; }

    h1, h2, h3 { font-family: 'Fraunces', serif !important; color: #1f2d2b; letter-spacing: -0.01em; }

    .hero {
        background: linear-gradient(135deg, #0f4c44 0%, #14342f 100%);
        border-radius: 22px;
        padding: 2.6rem 2.8rem;
        color: #f3efe7;
        position: relative;
        overflow: hidden;
        box-shadow: 0 18px 40px -20px rgba(15,76,68,0.55);
    }
    .hero:after {
        content: "";
        position: absolute; right: -60px; top: -60px;
        width: 240px; height: 240px; border-radius: 50%;
        background: radial-gradient(circle, rgba(232,101,79,0.45), transparent 70%);
    }
    .hero h1 { color: #ffffff !important; font-size: 2.5rem; margin: 0 0 .4rem 0; font-weight: 600; }
    .hero p  { color: #d6e3df; font-size: 1.02rem; max-width: 60ch; margin: 0; line-height: 1.55; }
    .hero .eyebrow {
        font-family: 'IBM Plex Sans'; text-transform: uppercase; letter-spacing: .22em;
        font-size: .72rem; color: #e8a89a; font-weight: 600; margin-bottom: .9rem;
    }
    .hero .pill {
        display:inline-block; margin-top:1.3rem; padding:.4rem .9rem; border-radius:999px;
        background: rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.18);
        font-size:.82rem; color:#eef3f1; margin-right:.5rem;
    }

    .metric-card {
        background: #ffffff; border: 1px solid #e4ddd0; border-radius: 16px;
        padding: 1.2rem 1.3rem; height: 100%;
        box-shadow: 0 6px 20px -16px rgba(31,45,43,0.4);
    }
    .metric-card .label {
        text-transform: uppercase; letter-spacing: .14em; font-size: .68rem;
        color: #7e8a85; font-weight: 600;
    }
    .metric-card .value {
        font-family: 'Fraunces', serif; font-size: 2.1rem; font-weight: 600; color: #0f4c44;
        line-height: 1.1; margin-top: .3rem;
    }
    .metric-card .delta { font-size: .82rem; margin-top: .25rem; }
    .delta-pos { color: #2a6b60; } .delta-neg { color: #c2412c; }

    .section-tag {
        font-family:'IBM Plex Sans'; text-transform:uppercase; letter-spacing:.2em;
        font-size:.72rem; color:#e8654f; font-weight:600; margin-bottom:.2rem;
    }
    .note {
        background:#f1ece3; border-left:3px solid #d9a441; border-radius:0 10px 10px 0;
        padding:.9rem 1.1rem; font-size:.9rem; color:#4a5552; line-height:1.5;
    }
    .stButton>button {
        background:#e8654f; color:#fff; border:none; border-radius:10px;
        padding:.6rem 1.4rem; font-weight:600; font-size:.95rem;
        transition: all .15s ease;
    }
    .stButton>button:hover { background:#d4513c; transform: translateY(-1px); }
    section[data-testid="stSidebar"] { background:#f1ece3; border-right:1px solid #e4ddd0; }
    section[data-testid="stSidebar"] h2 { font-size:1.1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Sans", color=INK, size=13),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(orientation="h", y=1.12, x=0),
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def get_data(n: int, seed: int, csv_bytes: bytes | None):
    if csv_bytes is not None:
        from io import BytesIO
        df = pd.read_csv(BytesIO(csv_bytes))
        missing = [c for c in fh.FEATURES + ["target"] if c not in df.columns]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")
        df = df[fh.FEATURES + ["target"]].copy()
    else:
        df = fh.load_heart(n=n, seed=seed)
    return df


def metric_card(col, label, value, delta=None, delta_pos=True):
    delta_html = ""
    if delta is not None:
        cls = "delta-pos" if delta_pos else "delta-neg"
        arrow = "▲" if delta_pos else "▼"
        delta_html = f'<div class="delta {cls}">{arrow} {delta}</div>'
    col.markdown(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div>{delta_html}</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Sidebar — controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## ⚙️ Simulation")
    st.caption("Configure the federated healthcare experiment.")

    uploaded = st.file_uploader("Upload your own heart.csv (optional)", type="csv")
    n_samples = st.slider("Synthetic patients", 800, 6000, 2000, 200,
                          disabled=uploaded is not None)
    seed = st.number_input("Random seed", 0, 9999, 42)

    st.divider()
    n_hospitals = st.slider("Number of hospitals", 2, 20, 3)
    distribution = st.radio(
        "Data distribution across hospitals",
        ["IID (balanced)", "Non-IID (label-skewed)"],
        help="IID: each hospital is representative. Non-IID: hospitals serve very different populations.",
    )
    weighted = st.toggle("Size-weighted FedAvg", value=True,
                         help="Larger hospitals contribute proportionally more.")

    st.divider()
    rounds = st.slider("Communication rounds", 5, 40, 15)
    local_epochs = st.slider("Local epochs / round", 1, 10, 3)
    lr = st.select_slider("Learning rate", [0.001, 0.005, 0.01, 0.05, 0.1], value=0.01)

    run = st.button("▶  Run simulation", width='stretch')


# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Privacy-preserving healthcare AI</div>
        <h1>FedHealth</h1>
        <p>Multiple hospitals train heart-disease risk models on their own patients and
        share only model parameters — never records. A central server averages them with
        Federated Averaging (FedAvg) into one stronger global model.</p>
        <span class="pill">🔒 No raw data shared</span>
        <span class="pill">🏥 Multi-hospital</span>
        <span class="pill">🧠 PyTorch + FedAvg</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")


# --------------------------------------------------------------------------- #
# Load data + overview
# --------------------------------------------------------------------------- #
try:
    df = get_data(n_samples, seed, uploaded.getvalue() if uploaded else None)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load data: {e}")
    st.stop()

splits = fh.prepare_splits(df, seed=seed)

c1, c2, c3, c4 = st.columns(4)
metric_card(c1, "Total patients", f"{len(df):,}")
metric_card(c2, "Features", f"{splits.n_features}")
metric_card(c3, "Disease prevalence", f"{df['target'].mean()*100:.1f}%")
metric_card(c4, "Hospitals", f"{n_hospitals}")

st.write("")
left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown('<div class="section-tag">Dataset</div>', unsafe_allow_html=True)
    st.markdown("### Patient cohort preview")
    st.dataframe(df.head(12), width='stretch', height=300)
with right:
    st.markdown('<div class="section-tag">Distribution</div>', unsafe_allow_html=True)
    st.markdown("### Age by outcome")
    fig = go.Figure()
    fig.add_histogram(x=df[df.target == 0]["age"], name="No disease",
                      marker_color=PINE_SOFT, opacity=0.75, nbinsx=25)
    fig.add_histogram(x=df[df.target == 1]["age"], name="Disease",
                      marker_color=CORAL, opacity=0.75, nbinsx=25)
    fig.update_layout(barmode="overlay", height=300, **PLOTLY_LAYOUT)
    fig.update_xaxes(gridcolor=LINE, title="Age")
    fig.update_yaxes(gridcolor=LINE, title="Patients")
    st.plotly_chart(fig, width='stretch')


# --------------------------------------------------------------------------- #
# Run simulation
# --------------------------------------------------------------------------- #
st.write("")
st.markdown('<div class="section-tag">Experiment</div>', unsafe_allow_html=True)
st.markdown("### Local vs. Federated vs. Centralized")

if not run:
    st.markdown(
        '<div class="note">Set your parameters in the sidebar and press '
        '<b>Run simulation</b>. The app will train each hospital alone, then federate '
        'them, and compare both against a centralized model that (hypothetically) pools '
        'all data in one place.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

# Partition data across hospitals.
if distribution.startswith("IID"):
    parts = fh.split_iid(splits.X_train, splits.y_train, n_hospitals, seed=seed)
else:
    parts = fh.split_noniid(splits.X_train, splits.y_train, n_hospitals)

# 1) Local-only baselines.
with st.spinner("Training each hospital independently…"):
    local_scores = [
        fh.run_local(Xa, ya, splits.X_test, splits.y_test, seed=seed)
        for Xa, ya in parts
    ]
best_local = max(local_scores, key=lambda s: s[1])

# 2) Federated training with live progress.
prog = st.progress(0.0, text="Federated round 0")
live_acc, live_auc = [], []

def _cb(r, total, acc, auc):
    live_acc.append(acc)
    live_auc.append(auc)
    prog.progress(r / total, text=f"Federated round {r}/{total} · AUC {auc:.3f}")

cfg = fh.FLConfig(rounds=rounds, local_epochs=local_epochs, lr=float(lr),
                  weighted=weighted, seed=seed)
result = fh.run_federated(parts, splits.X_test, splits.y_test, cfg, progress=_cb)
prog.empty()

# 3) Centralized upper bound.
with st.spinner("Training centralized model (all data pooled)…"):
    cen_acc, cen_auc = fh.run_local(
        splits.X_train, splits.y_train, splits.X_test, splits.y_test, seed=seed
    )

# --- Headline metrics ---
fed_auc = result.final_auc
m1, m2, m3 = st.columns(3)
metric_card(m1, "Best single hospital (AUC)", f"{best_local[1]:.3f}")
metric_card(
    m2, "Federated global (AUC)", f"{fed_auc:.3f}",
    delta=f"{(fed_auc - best_local[1])*100:+.1f} pts vs best local",
    delta_pos=fed_auc >= best_local[1],
)
metric_card(
    m3, "Centralized (AUC)", f"{cen_auc:.3f}",
    delta=f"{(fed_auc - cen_auc)*100:+.1f} pts gap", delta_pos=fed_auc >= cen_auc,
)

st.write("")
g1, g2 = st.columns([3, 2], gap="large")

# Convergence curve
with g1:
    st.markdown("#### Federated convergence")
    xs = list(range(1, len(result.history) + 1))
    fig = go.Figure()
    fig.add_scatter(x=xs, y=[h[1] for h in result.history], name="Global AUC",
                    mode="lines+markers", line=dict(color=PINE, width=3),
                    marker=dict(size=7))
    fig.add_scatter(x=xs, y=[h[0] for h in result.history], name="Global accuracy",
                    mode="lines+markers", line=dict(color=CORAL, width=2, dash="dot"),
                    marker=dict(size=6))
    fig.add_hline(y=best_local[1], line=dict(color=GOLD, dash="dash"),
                  annotation_text="best local AUC", annotation_position="bottom right")
    fig.add_hline(y=cen_auc, line=dict(color="#9aa6a1", dash="dot"),
                  annotation_text="centralized AUC", annotation_position="top right")
    fig.update_layout(height=380, **PLOTLY_LAYOUT)
    fig.update_xaxes(gridcolor=LINE, title="Communication round")
    fig.update_yaxes(gridcolor=LINE, title="Score")
    st.plotly_chart(fig, width='stretch')

# Per-hospital breakdown
with g2:
    st.markdown("#### Per-hospital profile")
    hosp_df = pd.DataFrame({
        "Hospital": [f"H{i+1}" for i in range(len(parts))],
        "Patients": result.hospital_sizes,
        "Disease rate": result.hospital_pos_rates,
        "Local AUC": [round(s[1], 3) for s in local_scores],
    })
    fig = go.Figure()
    fig.add_bar(x=hosp_df["Hospital"], y=hosp_df["Disease rate"], name="Disease rate",
                marker_color=CORAL, opacity=0.85)
    fig.add_scatter(x=hosp_df["Hospital"], y=hosp_df["Local AUC"], name="Local AUC",
                    mode="lines+markers", line=dict(color=PINE, width=3),
                    yaxis="y", marker=dict(size=8))
    fig.update_layout(height=380, **PLOTLY_LAYOUT)
    fig.update_xaxes(title="")
    fig.update_yaxes(gridcolor=LINE, range=[0, 1])
    st.plotly_chart(fig, width='stretch')
    st.dataframe(hosp_df, width='stretch', hide_index=True)

# --- Interpretation ---
st.write("")
if distribution.startswith("Non-IID"):
    msg = (
        "With <b>non-IID</b> data, hospitals see very different patient populations "
        "(notice the spread in disease rates). FedAvg still learns, but convergence is "
        "noisier and the global model is pulled between conflicting local optima — the "
        "central challenge in real federated healthcare AI."
    )
else:
    gain = (fed_auc - best_local[1]) * 100
    msg = (
        f"With <b>IID</b> data, the federated model reaches <b>{fed_auc:.3f}</b> AUC — "
        f"about <b>{gain:+.1f}</b> points versus the best hospital training alone, and "
        f"it closely tracks the centralized upper bound of {cen_auc:.3f}, "
        "all without any patient records leaving a hospital."
    )
st.markdown(f'<div class="note">{msg}</div>', unsafe_allow_html=True)

st.write("")
st.caption(
    "⚠️ Educational demo. Synthetic data unless you upload your own. Parameter sharing "
    "is more private than sharing records but can still leak information — production "
    "systems add secure aggregation and/or differential privacy."
)
