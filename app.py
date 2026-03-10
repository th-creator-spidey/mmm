"""
Bayesian MMM — Streamlit Web App
Run:  streamlit run app.py
"""

import hashlib, warnings, pickle, io, os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pymc as pm
import arviz as az

warnings.filterwarnings("ignore")

from model_core import (
    TACTIC_CONFIGS, CONTROL_META, DEFAULT_CONFIG,
    get_config, generate_sample_data, build_model,
    extract_params, response_curve, marginal_roi_curve,
    optimize_budget, predict_total_sales,
    hill_np, channel_response,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Klick Health MMM",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root & body ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background: #F0F4F8; }

/* ── Hide default Streamlit chrome (keep sidebar toggle intact) ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; padding-bottom: 2rem !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1628 0%, #122040 60%, #1A2E55 100%) !important;
    border-right: 1px solid #FF6B2B22;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div:not([data-testid]),
section[data-testid="stSidebar"] .stMarkdown { color: #E8EDF5 !important; }
section[data-testid="stSidebar"] .stRadio > label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stNumberInput label { color: #A8B8D0 !important; font-size: 0.78rem !important; }
section[data-testid="stSidebar"] .stMarkdown h2 { color: #FF6B2B !important; font-size: 0.9rem !important; font-weight: 700 !important; letter-spacing: 0.05em; text-transform: uppercase; }
section[data-testid="stSidebar"] hr { border-color: #FFFFFF18 !important; }
section[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #FF6B2B, #E8431B) !important;
    border: none !important; color: white !important; font-weight: 600 !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] .stDownloadButton > button {
    background: transparent !important; border: 1px solid #FFFFFF30 !important;
    color: #A8B8D0 !important; font-size: 0.78rem !important;
}
section[data-testid="stSidebar"] .stDownloadButton > button:hover {
    border-color: #FF6B2B88 !important; color: #FF6B2B !important;
}
section[data-testid="stSidebar"] .stSuccess { background: #0A3A1A !important; border-left: 3px solid #22C55E !important; }
section[data-testid="stSidebar"] .stInfo { background: #0A2040 !important; border-left: 3px solid #3B82F6 !important; }
section[data-testid="stSidebar"] .stWarning { background: #2A1A00 !important; border-left: 3px solid #F59E0B !important; }
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] select { background: #FFFFFF12 !important; border: 1px solid #FFFFFF20 !important; color: #E8EDF5 !important; border-radius: 6px !important; }
section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label { color: #C8D4E4 !important; }
section[data-testid="stSidebar"] .stExpander { border: 1px solid #FFFFFF15 !important; background: #FFFFFF08 !important; border-radius: 8px !important; }
section[data-testid="stSidebar"] .stExpander summary { color: #C8D4E4 !important; }

/* ── Keep sidebar toggle button visible ── */
[data-testid="collapsedControl"] { display: block !important; visibility: visible !important; }
[data-testid="collapsedControl"] svg { color: #0A1628 !important; fill: #0A1628 !important; }

/* ── Hero header ── */
.klick-hero {
    background: linear-gradient(135deg, #0A1628 0%, #1A2E55 40%, #122040 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 4px 24px rgba(0,0,0,0.18);
    border: 1px solid #FFFFFF0A;
}
.klick-hero-left h1 {
    color: white !important;
    font-size: 1.9rem !important;
    font-weight: 800 !important;
    margin: 0 0 0.3rem 0 !important;
    line-height: 1.2 !important;
    letter-spacing: -0.02em;
}
.klick-hero-left p {
    color: #A8B8D0 !important;
    font-size: 0.88rem !important;
    margin: 0 !important;
}
.klick-badge {
    background: linear-gradient(135deg, #FF6B2B, #E8431B);
    color: white !important;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.72rem !important;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    display: inline-block;
    margin-top: 0.5rem;
}
.klick-logo-text {
    text-align: right;
    color: #FFFFFF40 !important;
}
.klick-logo-text span {
    font-size: 1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em;
    color: #FFFFFF60 !important;
}

/* ── KPI cards ── */
.kpi-row { display: flex; gap: 1rem; margin-bottom: 1.25rem; }
.kpi-card {
    flex: 1;
    background: white;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    border-top: 3px solid #FF6B2B;
    min-width: 0;
}
.kpi-card.blue  { border-top-color: #3B82F6; }
.kpi-card.teal  { border-top-color: #14B8A6; }
.kpi-card.green { border-top-color: #22C55E; }
.kpi-card.navy  { border-top-color: #1A2E55; }
.kpi-label { font-size: 0.72rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.3rem; }
.kpi-value { font-size: 1.55rem; font-weight: 800; color: #0A1628; line-height: 1; }
.kpi-delta { font-size: 0.78rem; font-weight: 600; margin-top: 0.25rem; }
.kpi-delta.pos { color: #22C55E; }
.kpi-delta.neg { color: #EF4444; }

/* ── Section cards ── */
.section-card {
    background: white;
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    border: 1px solid #E2E8F0;
}
.section-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid #F1F5F9;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: white !important;
    border-radius: 10px 10px 0 0 !important;
    padding: 0.4rem 0.4rem 0 !important;
    gap: 0.2rem !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.stTabs [data-baseweb="tab"] {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: #64748B !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 0.55rem 1.1rem !important;
    border: none !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    color: #0A1628 !important;
    background: #F0F4F8 !important;
    border-bottom: 3px solid #FF6B2B !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: white !important;
    border-radius: 0 12px 12px 12px !important;
    padding: 1.5rem !important;
    box-shadow: 0 1px 6px rgba(0,0,0,0.06);
}

/* ── Metric overrides ── */
[data-testid="metric-container"] {
    background: white !important;
    border-radius: 10px !important;
    padding: 1rem 1.2rem !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
    border: 1px solid #E2E8F0 !important;
}
[data-testid="metric-container"] label { color: #64748B !important; font-size: 0.75rem !important; font-weight: 600 !important; text-transform: uppercase !important; letter-spacing: 0.05em !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { font-size: 1.4rem !important; font-weight: 800 !important; color: #0A1628 !important; }
[data-testid="metric-container"] [data-testid="stMetricDelta"] { font-size: 0.8rem !important; font-weight: 600 !important; }

/* ── Buttons ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #FF6B2B, #E8431B) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.5rem !important;
    letter-spacing: 0.02em;
    box-shadow: 0 3px 12px #FF6B2B44 !important;
    transition: all 0.2s ease !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 5px 18px #FF6B2B66 !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"] {
    border: 1px solid #CBD5E1 !important;
    color: #475569 !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    background: white !important;
}

/* ── Dataframes ── */
.stDataFrame { border-radius: 10px !important; overflow: hidden !important; box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #FF6B2B !important; }

/* ── Info / warning / success / error ── */
.stInfo    { background: #EFF6FF !important; border-left: 4px solid #3B82F6 !important; border-radius: 8px !important; }
.stSuccess { background: #F0FDF4 !important; border-left: 4px solid #22C55E !important; border-radius: 8px !important; }
.stWarning { background: #FFFBEB !important; border-left: 4px solid #F59E0B !important; border-radius: 8px !important; }
.stError   { background: #FEF2F2 !important; border-left: 4px solid #EF4444 !important; border-radius: 8px !important; }

/* ── FAQ expanders ── */
.streamlit-expanderHeader {
    font-weight: 600 !important;
    color: #1E3A5F !important;
    background: #F8FAFC !important;
    border-radius: 8px !important;
}
.streamlit-expanderContent {
    background: white !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 0 0 8px 8px !important;
}

/* ── Chat ── */
[data-testid="chat-message-container"] {
    background: white !important;
    border-radius: 12px !important;
    border: 1px solid #E2E8F0 !important;
    margin-bottom: 0.75rem !important;
}
.stChatInput textarea {
    border: 2px solid #E2E8F0 !important;
    border-radius: 10px !important;
    background: white !important;
}
.stChatInput textarea:focus { border-color: #FF6B2B !important; }

/* ── Footer ── */
.klick-footer {
    text-align: center;
    padding: 1.5rem 0 0.5rem;
    color: #94A3B8;
    font-size: 0.72rem;
    border-top: 1px solid #E2E8F0;
    margin-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = [
    "#4285F4","#34A853","#1877F2","#FF4500",
    "#8B5CF6","#EC4899","#F59E0B","#10B981",
    "#EF4444","#6366F1","#14B8A6","#F97316",
]

def ch_color(ch: str, channels: list) -> str:
    cfg = get_config(ch)
    if cfg.get("color") and cfg["color"] != DEFAULT_CONFIG["color"]:
        return cfg["color"]
    return PALETTE[channels.index(ch) % len(PALETTE)]


# ── Utilities ─────────────────────────────────────────────────────────────────

def df_hash(df: pd.DataFrame) -> str:
    return hashlib.md5(
        pd.util.hash_pandas_object(df, index=True).values
    ).hexdigest()[:12]


def fmt_currency(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"${v/1e6:.2f}M"
    if abs(v) >= 1_000:
        return f"${v/1e3:.1f}K"
    return f"${v:.0f}"


def fmt_number(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"{v/1e6:.2f}M"
    if abs(v) >= 1_000:
        return f"{v/1e3:.1f}K"
    return f"{v:.0f}"


# ── Column auto-detection ─────────────────────────────────────────────────────

METRIC_SUFFIXES = ["_spend", "_impressions", "_clicks"]
CONTROL_HINTS   = ["visibility", "geo", "ai_visibility", "seo", "organic", "index"]


def detect_columns(df: pd.DataFrame) -> dict:
    """
    Returns:
      {
        "date_col":    str | None,
        "revenue_col": str | None,
        "tactics": {
            tactic_key: {"spend": col, "impressions": col, "clicks": col}
        },
        "control_cols": [col, ...]
      }
    """
    cols = list(df.columns)
    result = {"date_col": None, "revenue_col": None, "tactics": {}, "control_cols": []}

    # Date
    for c in cols:
        if c.lower() in ("week", "date", "week_start", "period", "time"):
            result["date_col"] = c
            break
    if result["date_col"] is None:
        # Try parse
        for c in cols:
            try:
                pd.to_datetime(df[c].head(3))
                result["date_col"] = c
                break
            except Exception:
                pass

    # Revenue — exact then substring
    REV_EXACT = ("revenue", "sales", "conversions", "orders", "revenue_usd")
    REV_SUBS  = ("revenue", "sales", "conversion", "order")
    for c in cols:
        cl = c.lower()
        if cl in REV_EXACT or any(s in cl for s in REV_SUBS):
            result["revenue_col"] = c
            break

    # Group columns by stripping known suffixes
    tactic_buckets: dict[str, dict] = {}
    unmatched = []

    for c in cols:
        if c == result["date_col"] or c == result["revenue_col"]:
            continue

        matched = False
        for sfx in METRIC_SUFFIXES:
            if c.lower().endswith(sfx):
                key  = c[: -len(sfx)]
                metric = sfx.lstrip("_")          # "spend" | "impressions" | "clicks"
                tactic_buckets.setdefault(key, {})[metric] = c
                matched = True
                break
        if not matched:
            unmatched.append(c)

    result["tactics"] = tactic_buckets

    # Controls
    for c in unmatched:
        if any(h in c.lower() for h in CONTROL_HINTS):
            result["control_cols"].append(c)

    return result


# ── CSV parsing ───────────────────────────────────────────────────────────────

def parse_csv(file, date_col: str, revenue_col: str,
              tactic_col_map: dict,   # {tactic_key: chosen_column}
              control_cols: list) -> tuple:
    """Returns (df, error_string)."""
    try:
        raw = pd.read_csv(file)
    except Exception as e:
        return None, f"Cannot read CSV: {e}"

    needed = [date_col, revenue_col] + list(tactic_col_map.values()) + control_cols
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        return None, f"Columns not found: {missing}"

    df = raw[list(dict.fromkeys(needed))].copy()
    df = df.rename(columns={date_col: "week", revenue_col: "revenue"})

    try:
        df["week"] = pd.to_datetime(df["week"])
    except Exception:
        return None, "Could not parse date column."

    for col in list(tactic_col_map.values()) + control_cols:
        renamed = col if col not in (date_col, revenue_col) else \
                  ("week" if col == date_col else "revenue")
        actual = renamed
        df[actual] = pd.to_numeric(df[actual], errors="coerce")
        if df[actual].isna().any():
            return None, f"Column '{col}' has non-numeric or missing values."

    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
    if df["revenue"].isna().any():
        return None, "Revenue column has non-numeric or missing values."

    df = df.sort_values("week").reset_index(drop=True)

    if len(df) < 12:
        return None, "Need at least 12 rows (weeks) for meaningful fitting."

    return df, None


# ── Model fitting ─────────────────────────────────────────────────────────────

def fit_model(df, channels, media_col_map, control_cols,
              n_advi=30_000, posterior_samples=1000) -> dict:
    """
    Fit via ADVI (variational inference) — works without g++/Xcode,
    ~30s vs ~3min for NUTS. Cache by df hash + channel config.
    """
    config_str = str(sorted(media_col_map.items())) + str(sorted(channels)) + str(control_cols)
    cache_key  = f"params_{df_hash(df)}_{hashlib.md5(config_str.encode()).hexdigest()[:8]}"

    if cache_key in st.session_state:
        return st.session_state[cache_key]

    model = build_model(df, channels, media_col_map, control_cols)
    with model:
        approx = pm.fit(n=n_advi, method="advi", progressbar=False,
                        callbacks=[pm.callbacks.CheckParametersConvergence(
                            diff="absolute", tolerance=0.01)])
        trace  = approx.sample(posterior_samples)

    params = extract_params(trace, df, channels, media_col_map, control_cols)
    st.session_state[cache_key] = params
    return params


# ── Sample CSV download ───────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def get_sample_csv_bytes() -> bytes:
    df = generate_sample_data()
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — Data source & configuration
# ─────────────────────────────────────────────────────────────────────────────

def sidebar_data_config():
    """
    Renders sidebar controls.
    Returns (df, channels, media_col_map, control_cols, ready_to_fit).
    """
    st.sidebar.markdown("""
    <div style="padding:1rem 0 0.5rem;text-align:center">
      <div style="font-size:1.1rem;font-weight:800;color:#FF6B2B;letter-spacing:0.05em">KLICK HEALTH</div>
      <div style="font-size:0.68rem;color:#607090;letter-spacing:0.12em;text-transform:uppercase;margin-top:2px">MMM Platform</div>
    </div>
    <hr style="border-color:#FFFFFF15;margin:0.5rem 0 1rem"/>
    """, unsafe_allow_html=True)
    st.sidebar.header("📂 Data")

    # Download sample CSV
    st.sidebar.download_button(
        "⬇️ Download sample CSV template",
        data=get_sample_csv_bytes(),
        file_name="mmm_sample_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

    source = st.sidebar.radio("Data source", ["Sample data", "Upload CSV"],
                              horizontal=True, label_visibility="collapsed")

    # ── Sample data path ──────────────────────────────────────────────────────
    if source == "Sample data":
        df = generate_sample_data()

        detected   = detect_columns(df)
        channels   = list(TACTIC_CONFIGS.keys())
        media_col_map = {ch: f"{ch}_spend" for ch in channels}
        ctrl_cols  = detected["control_cols"]

        st.sidebar.success(f"Sample data: {len(df)} weeks, {len(channels)} channels")
        return df, channels, media_col_map, ctrl_cols, True

    # ── Upload path ───────────────────────────────────────────────────────────
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

    if uploaded is None:
        st.sidebar.info("Upload a CSV or use sample data.")
        return None, [], {}, [], False

    # Cache raw parse
    raw_key = f"raw_df_{uploaded.name}_{uploaded.size}"
    if raw_key not in st.session_state:
        try:
            raw = pd.read_csv(uploaded)
            st.session_state[raw_key] = raw
        except Exception as e:
            st.sidebar.error(f"Cannot read file: {e}")
            return None, [], {}, [], False
    raw = st.session_state[raw_key]

    detected = detect_columns(raw)
    all_cols = list(raw.columns)
    sel_opts = ["— select —"] + all_cols

    with st.sidebar.expander("🗂️ Column mapping", expanded=True):

        st.markdown("**Outcome & Date**")
        c1, c2 = st.columns(2)
        date_col = c1.selectbox(
            "Date", sel_opts,
            index=sel_opts.index(detected["date_col"]) if detected["date_col"] in sel_opts else 0,
            key="map_date",
        )
        revenue_col = c2.selectbox(
            "Revenue/Sales", sel_opts,
            index=sel_opts.index(detected["revenue_col"]) if detected["revenue_col"] in sel_opts else 0,
            key="map_revenue",
        )

        st.markdown("---")
        st.markdown("**Media channels** — pick a metric to use per tactic")
        st.caption("(spend / impressions / clicks)")

        # Build tactic rows from auto-detected buckets + known tactics not yet in CSV
        all_tactic_keys = list(TACTIC_CONFIGS.keys())
        detected_tactics = detected.get("tactics", {})

        # Merge: use detected if present, else allow manual
        tactic_rows = {}
        for key in detected_tactics:
            tactic_rows[key] = detected_tactics[key]
        # Also allow adding known tactics not detected
        for key in all_tactic_keys:
            if key not in tactic_rows:
                tactic_rows[key] = {}

        media_col_map = {}
        active_channels = []

        for tactic_key, bucket in tactic_rows.items():
            cfg        = get_config(tactic_key)
            label      = cfg["label"] if cfg["label"] else tactic_key
            available  = list(bucket.values())  # detected cols for this tactic
            metric_cols = ["— skip —"] + available + \
                          [c for c in all_cols if c not in available
                           and c not in (date_col, revenue_col)]

            chosen = st.selectbox(
                f"{label}",
                metric_cols,
                index=1 if available else 0,    # default to first detected metric
                key=f"map_{tactic_key}",
                help=f"Auto-detected: {bucket}" if bucket else "No columns auto-detected",
            )
            if chosen != "— skip —":
                media_col_map[tactic_key] = chosen
                active_channels.append(tactic_key)

        st.markdown("---")
        st.markdown("**Control variables** (exogenous, not in optimizer)")
        ctrl_default = detected.get("control_cols", [])
        ctrl_options = [c for c in all_cols if c not in (date_col, revenue_col)]
        ctrl_cols = st.multiselect(
            "Select control columns",
            ctrl_options,
            default=[c for c in ctrl_default if c in ctrl_options],
            key="ctrl_cols",
        )

        confirm = st.button("✅ Load & fit model", type="primary", use_container_width=True)

    # Gate: only proceed after confirm
    if not confirm and "user_df" not in st.session_state:
        st.sidebar.warning("Confirm mapping to load data.")
        return None, [], {}, [], False

    if confirm:
        if date_col == "— select —" or revenue_col == "— select —":
            st.sidebar.error("Please select Date and Revenue columns.")
            return None, [], {}, [], False
        if not active_channels:
            st.sidebar.error("Select at least one media channel.")
            return None, [], {}, [], False

        uploaded.seek(0)
        df, err = parse_csv(uploaded, date_col, revenue_col, media_col_map, ctrl_cols)
        if err:
            st.sidebar.error(err)
            return None, [], {}, [], False

        st.session_state["user_df"]          = df
        st.session_state["user_channels"]    = active_channels
        st.session_state["user_col_map"]     = media_col_map
        st.session_state["user_ctrl_cols"]   = ctrl_cols
        st.sidebar.success(f"Loaded {len(df)} rows, {len(active_channels)} channels ✓")

    if "user_df" not in st.session_state:
        return None, [], {}, [], False

    return (
        st.session_state["user_df"],
        st.session_state["user_channels"],
        st.session_state["user_col_map"],
        st.session_state["user_ctrl_cols"],
        True,
    )


# ── Chart helpers ─────────────────────────────────────────────────────────────

def make_decomposition_chart(df, params, channels):
    n    = len(df)
    base = np.full(n, params["intercept"])
    contribs = {}
    for ch in channels:
        col = next(
            (k for k in params if k == f"{ch}__x_max"), None
        )
        x_raw = df.get(
            st.session_state.get("user_col_map", {ch: f"{ch}_spend"}).get(ch, f"{ch}_spend"),
            pd.Series(np.zeros(n))
        ).values
        contribs[ch] = channel_response(
            x_raw,
            params[f"{ch}__coef"], params[f"{ch}__decay"],
            params[f"{ch}__alpha"], params[f"{ch}__K"],
            params[f"{ch}__x_max"],
        )

    x_ax = df["week"] if "week" in df.columns else np.arange(n)
    fig  = go.Figure()
    fig.add_trace(go.Scatter(x=x_ax, y=base, stackgroup="one",
                             name="Baseline", fillcolor="#AB63FA", line=dict(width=0)))
    for ch in channels:
        cfg = get_config(ch)
        fig.add_trace(go.Scatter(x=x_ax, y=contribs[ch], stackgroup="one",
                                 name=cfg["label"],
                                 fillcolor=ch_color(ch, channels),
                                 line=dict(width=0)))
    fig.add_trace(go.Scatter(x=x_ax, y=df["revenue"], mode="lines",
                             name="Actual Revenue",
                             line=dict(color="black", width=1.5, dash="dot")))
    fig.update_layout(
        title=dict(text="Revenue Decomposition", font=dict(size=14, color="#0A1628", family="Inter")),
        xaxis_title="Week", yaxis_title="Revenue ($)", hovermode="x unified",
        legend=dict(orientation="h", y=-0.25, font=dict(size=11)),
        plot_bgcolor="white", paper_bgcolor="white", height=440,
        font=dict(family="Inter", color="#475569"),
        xaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        yaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        margin=dict(l=10, r=10, t=40, b=20),
    )
    return fig


def make_response_grid(params, channels, current_weekly):
    """N-channel response curves in a responsive 2-col grid."""
    n_ch  = len(channels)
    n_cols = min(3, n_ch)
    n_rows = int(np.ceil(n_ch / n_cols))
    titles = [get_config(ch)["label"] for ch in channels]
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=titles)

    for idx, ch in enumerate(channels):
        row = idx // n_cols + 1
        col = idx %  n_cols + 1
        grid, rev = response_curve(ch, params)
        color = ch_color(ch, channels)
        fig.add_trace(go.Scatter(x=grid, y=rev, mode="lines",
                                 line=dict(color=color, width=2),
                                 showlegend=False), row=row, col=col)
        cur = current_weekly.get(ch, 0)
        cur_rev = params[f"{ch}__coef"] * hill_np(
            np.array([cur]) / params[f"{ch}__x_max"],
            params[f"{ch}__alpha"], params[f"{ch}__K"])[0]
        fig.add_trace(go.Scatter(x=[cur], y=[cur_rev], mode="markers",
                                 marker=dict(color="red", size=9, symbol="x"),
                                 name="Current" if idx == 0 else None,
                                 showlegend=(idx == 0)), row=row, col=col)
        fig.update_xaxes(title_text="Media Input", row=row, col=col)
        if col == 1:
            fig.update_yaxes(title_text="Revenue Contribution", row=row, col=col)

    fig.update_layout(
        height=300 * n_rows,
        title=dict(text="Channel Response Curves", font=dict(size=14, color="#0A1628", family="Inter")),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter", color="#475569"),
        margin=dict(l=10, r=10, t=50, b=20),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    return fig


def make_mroi_grid(params, channels, current_weekly, opt_weekly):
    n_ch  = len(channels)
    n_cols = min(3, n_ch)
    n_rows = int(np.ceil(n_ch / n_cols))
    titles = [get_config(ch)["label"] for ch in channels]
    fig    = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=titles)

    for idx, ch in enumerate(channels):
        row = idx // n_cols + 1
        col = idx %  n_cols + 1
        grid, mroi = marginal_roi_curve(ch, params)
        color = ch_color(ch, channels)
        fig.add_trace(go.Scatter(x=grid, y=mroi, mode="lines",
                                 line=dict(color=color, width=2),
                                 showlegend=False), row=row, col=col)

        for val, mcolor, sym, lbl in [
            (current_weekly.get(ch, 0), "orange", "circle", "Current"),
            (opt_weekly.get(ch, 0),     "green",  "star",   "Optimal"),
        ]:
            i = int(np.searchsorted(grid, val))
            if 0 < i < len(mroi):
                fig.add_trace(go.Scatter(
                    x=[grid[i]], y=[mroi[i]], mode="markers",
                    marker=dict(color=mcolor, size=10, symbol=sym),
                    name=lbl, showlegend=(idx == 0),
                ), row=row, col=col)

        fig.update_xaxes(title_text="Media Input", row=row, col=col)
        if col == 1:
            fig.update_yaxes(title_text="Marginal ROI", row=row, col=col)

    fig.add_hline(y=1.0, line_dash="dash", line_color="#94A3B8",
                  annotation_text="Break-even ROI", annotation_font_size=10)
    fig.update_layout(
        height=300 * n_rows,
        title=dict(text="Marginal ROI Curves", font=dict(size=14, color="#0A1628", family="Inter")),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter", color="#475569"),
        margin=dict(l=10, r=10, t=50, b=20),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0")
    return fig


def make_allocation_bar(current_annual, opt_annual, channels):
    labels = [get_config(ch)["label"] for ch in channels]
    colors = [ch_color(ch, channels) for ch in channels]
    fig = go.Figure([
        go.Bar(name="Current",   x=labels,
               y=[current_annual.get(ch, 0) / 1e3 for ch in channels],
               marker_color=colors, opacity=0.50),
        go.Bar(name="Optimized", x=labels,
               y=[opt_annual.get(ch, 0) / 1e3 for ch in channels],
               marker_color=colors, opacity=1.0),
    ])
    fig.update_layout(
        barmode="group",
        title=dict(text="Allocation: Current vs Optimized", font=dict(size=14, color="#0A1628", family="Inter")),
        yaxis_title="Annual Spend ($K)", plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", y=-0.2, font=dict(size=11)),
        font=dict(family="Inter", color="#475569"), height=400,
        xaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        yaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        margin=dict(l=10, r=10, t=40, b=20),
    )
    return fig


def make_waterfall(cur_total, opt_result, channels):
    labels  = ["Current"] + [get_config(ch)["label"] + " Δ" for ch in channels] + ["Optimized"]
    deltas  = [opt_result["channel_contribution"].get(ch, 0) -
               opt_result.get("cur_contrib", {}).get(ch, 0)
               for ch in channels]
    measure = ["absolute"] + ["relative"] * len(channels) + ["total"]

    fig = go.Figure(go.Waterfall(
        orientation="v", measure=measure, x=labels,
        y=[cur_total] + deltas + [0],
        connector={"line": {"color": "#555"}},
        increasing={"marker": {"color": "#00CC96"}},
        decreasing={"marker": {"color": "#EF553B"}},
        totals={"marker": {"color": "#636EFA"}},
    ))
    fig.update_layout(
        title=dict(text="Revenue Lift from Reallocation", font=dict(size=14, color="#0A1628", family="Inter")),
        yaxis_title="Revenue ($)", plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter", color="#475569"), height=420,
        xaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        yaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        margin=dict(l=10, r=10, t=40, b=20),
    )
    return fig


# ── Attribution pie ───────────────────────────────────────────────────────────

def make_attribution_pie(df, params, channels, media_col_map):
    n    = len(df)
    base = params["intercept"] * n
    vals   = [base]
    labels = ["Baseline"]
    colors = ["#AB63FA"]
    for ch in channels:
        col = media_col_map.get(ch, f"{ch}_spend")
        x   = df[col].values if col in df.columns else np.zeros(n)
        c = channel_response(x, params[f"{ch}__coef"], params[f"{ch}__decay"],
                             params[f"{ch}__alpha"], params[f"{ch}__K"],
                             params[f"{ch}__x_max"]).sum()
        vals.append(max(c, 0))
        labels.append(get_config(ch)["label"])
        colors.append(ch_color(ch, channels))

    fig = px.pie(values=vals, names=labels, title="Revenue Attribution",
                 color_discrete_sequence=colors, hole=0.42)
    fig.update_traces(textinfo="percent", textfont_size=11,
                      marker=dict(line=dict(color="white", width=2)))
    fig.update_layout(
        title=dict(text="Revenue Attribution", font=dict(size=14, color="#0A1628", family="Inter")),
        legend=dict(font=dict(size=11, family="Inter")),
        paper_bgcolor="white", font=dict(family="Inter", color="#475569"),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Branded hero header ────────────────────────────────────────────────────
    st.markdown("""
    <div class="klick-hero">
      <div class="klick-hero-left">
        <h1>Marketing Mix Model</h1>
        <p>Bayesian inference · Adstock carryover · Hill saturation · Budget optimizer</p>
        <span class="klick-badge">Powered by Klick Health</span>
      </div>
      <div class="klick-logo-text">
        <span>KLICK<br>HEALTH</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Data + config from sidebar ────────────────────────────────────────────
    df, channels, media_col_map, control_cols, ready = sidebar_data_config()

    if not ready or df is None:
        # Landing state — show feature cards
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""<div class="section-card">
            <div class="section-title">📊 Multi-Channel Attribution</div>
            <p style="color:#475569;font-size:0.85rem;line-height:1.6">
            Quantify the revenue contribution of every media channel — paid search,
            social, video, programmatic, and email — using a fully Bayesian model
            with informative priors.</p></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("""<div class="section-card">
            <div class="section-title">📈 Response Curves</div>
            <p style="color:#475569;font-size:0.85rem;line-height:1.6">
            Visualise Hill saturation curves and marginal ROI for each tactic.
            Identify which channels are over- or under-invested relative to
            their diminishing-returns inflection points.</p></div>""", unsafe_allow_html=True)
        with c3:
            st.markdown("""<div class="section-card">
            <div class="section-title">🎯 Budget Optimizer</div>
            <p style="color:#475569;font-size:0.85rem;line-height:1.6">
            Maximize predicted revenue within your total budget using constrained
            SLSQP optimization. Set per-channel floor/ceiling constraints and
            export the plan as CSV.</p></div>""", unsafe_allow_html=True)

        c4, c5, c6 = st.columns(3)
        with c4:
            st.markdown("""<div class="section-card">
            <div class="section-title">🔬 17 Digital Tactics</div>
            <p style="color:#475569;font-size:0.85rem;line-height:1.6">
            Pre-configured priors for Google & Bing search, Meta, TikTok, LinkedIn,
            Pinterest, Reddit, X, YouTube, CTV, deepIntent, PulsePoint, DV360,
            Amazon DSP, and Email CRM.</p></div>""", unsafe_allow_html=True)
        with c5:
            st.markdown("""<div class="section-card">
            <div class="section-title">🤖 AI Assistant</div>
            <p style="color:#475569;font-size:0.85rem;line-height:1.6">
            Ask Claude questions about your model results in plain language —
            "Which channel is near saturation?", "Why cut Reddit spend?" —
            with context automatically injected from your fitted model.</p></div>""", unsafe_allow_html=True)
        with c6:
            st.markdown("""<div class="section-card">
            <div class="section-title">📂 Bring Your Own Data</div>
            <p style="color:#475569;font-size:0.85rem;line-height:1.6">
            Upload any weekly CSV. The app auto-detects date, revenue, spend,
            impression, and click columns and maps them to model channels.
            Download a sample template to get started.</p></div>""", unsafe_allow_html=True)

        st.markdown("""<div style="text-align:center;padding:1.5rem;color:#94A3B8;font-size:0.82rem">
        👈&nbsp; Select a data source in the sidebar to begin.
        </div>""", unsafe_allow_html=True)
        return

    # ── Fit model ─────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="background:#FFF7F3;border:1px solid #FF6B2B44;border-radius:10px;
                padding:0.9rem 1.2rem;margin-bottom:1rem;display:flex;align-items:center;gap:0.75rem">
      <span style="font-size:1.2rem">⚙️</span>
      <span style="color:#0A1628;font-weight:600;font-size:0.88rem">
        Fitting Bayesian model &nbsp;·&nbsp; {len(channels)} channels &nbsp;·&nbsp;
        <span style="color:#64748B;font-weight:400">first run ~2–3 min, then cached</span>
      </span>
    </div>
    """, unsafe_allow_html=True)
    with st.spinner(""):
        params = fit_model(df, channels, media_col_map, control_cols)

    # ── Optimizer sidebar controls ────────────────────────────────────────────
    with st.sidebar:
        st.markdown("---")
        st.subheader("💰 Budget Optimizer")

        n_weeks_sim = st.number_input("Horizon (weeks)", 4, 260, 52, step=4)
        total_budget = st.number_input(
            "Total budget ($)", min_value=10_000, max_value=500_000_000,
            value=5_000_000, step=100_000, format="%d",
        )

        st.markdown("**Current allocation (% of budget)**")
        equal_pct = round(100 / len(channels), 1)
        cur_pcts  = {}
        for ch in channels:
            cfg = get_config(ch)
            cur_pcts[ch] = st.number_input(
                f"{cfg['label']} (%)", 0.0, 100.0,
                value=equal_pct, step=0.5, format="%.1f",
                key=f"cur_pct_{ch}",
            )

        total_pct = sum(cur_pcts.values())
        if abs(total_pct - 100) > 1:
            st.warning(f"Allocations sum to {total_pct:.1f}% (should be ~100%)")

        st.markdown("**Constraints (%)**")
        col_a, col_b = st.columns(2)
        min_pct = col_a.slider("Min/channel", 0, 30, 5)
        max_pct = col_b.slider("Max/channel", 30, 100, 60)

        if st.button("🔄 Re-fit model", use_container_width=True):
            keys_to_del = [k for k in st.session_state if k.startswith("params_")]
            for k in keys_to_del:
                del st.session_state[k]
            st.rerun()

    current_annual  = {ch: cur_pcts[ch] / 100 * total_budget for ch in channels}
    current_weekly  = {ch: v / n_weeks_sim for ch, v in current_annual.items()}

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_data, tab_model, tab_curves, tab_opt, tab_faq, tab_chat = st.tabs([
        "🗃️ Data", "📈 Model", "📉 Response Curves", "🎯 Budget Optimizer",
        "❓ FAQ", "💬 AI Assistant",
    ])

    # ─── TAB: DATA ────────────────────────────────────────────────────────────
    with tab_data:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Weeks",         len(df))
        c2.metric("Channels",      len(channels))
        c3.metric("Avg Revenue",   fmt_currency(df["revenue"].mean()))
        c4.metric("Controls",      len(control_cols))

        # Spend / metric time series
        metric_col_tabs = st.tabs(
            ["Revenue"] +
            [get_config(ch)["label"] for ch in channels] +
            (["Controls"] if control_cols else [])
        )

        with metric_col_tabs[0]:
            fig_rev = go.Figure(go.Scatter(
                x=df["week"], y=df["revenue"], mode="lines",
                line=dict(color="#FF6B2B", width=2.5), name="Revenue",
                fill="tozeroy", fillcolor="rgba(255,107,43,0.08)",
            ))
            fig_rev.update_layout(
                title=dict(text="Weekly Revenue", font=dict(size=14, color="#0A1628", family="Inter")),
                yaxis_title="Revenue ($)", plot_bgcolor="white", paper_bgcolor="white",
                height=320, font=dict(family="Inter", color="#475569"),
                xaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0"),
                yaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0"),
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_rev, use_container_width=True)

        for i, ch in enumerate(channels, 1):
            with metric_col_tabs[i]:
                col    = media_col_map.get(ch, f"{ch}_spend")
                cfg    = get_config(ch)
                bucket = {
                    sfx.lstrip("_"): f"{ch}{sfx}"
                    for sfx in ["_spend", "_impressions", "_clicks"]
                    if f"{ch}{sfx}" in df.columns
                }
                # Show all available metrics for this tactic
                sub_cols = list(bucket.values())
                sub_cols_present = [c for c in sub_cols if c in df.columns]

                fig_ch = go.Figure()
                for sc in sub_cols_present:
                    fig_ch.add_trace(go.Scatter(
                        x=df["week"], y=df[sc], mode="lines",
                        name=sc.split("_")[-1].title(),
                    ))
                fig_ch.update_layout(
                    title=f"{cfg['label']} — weekly metrics",
                    yaxis_title="Value", plot_bgcolor="white",
                    legend=dict(orientation="h", y=-0.2), height=320,
                )
                st.plotly_chart(fig_ch, use_container_width=True)
                st.caption(f"Model uses: **{col}**")

        if control_cols:
            with metric_col_tabs[-1]:
                fig_ctrl = go.Figure()
                for cc in control_cols:
                    fig_ctrl.add_trace(go.Scatter(
                        x=df["week"], y=df[cc], mode="lines", name=cc,
                    ))
                fig_ctrl.update_layout(title="Control Variables",
                                       plot_bgcolor="white", height=320)
                st.plotly_chart(fig_ctrl, use_container_width=True)

        # Raw data table (first 30 rows)
        with st.expander("📋 Raw data (first 30 rows)"):
            st.dataframe(df.head(30), use_container_width=True)

        # Correlation with revenue
        st.subheader("Correlation with Revenue")
        corr_data = {get_config(ch)["label"]: df[media_col_map[ch]] for ch in channels}
        corr_df   = pd.DataFrame(corr_data)
        corr_df["Revenue"] = df["revenue"]
        corr      = corr_df.corr()[["Revenue"]].drop("Revenue").rename(
            columns={"Revenue": "Pearson r"}
        )
        st.dataframe(
            corr.style.background_gradient(cmap="RdYlGn", vmin=-1, vmax=1),
            use_container_width=True,
        )

    # ─── TAB: MODEL ───────────────────────────────────────────────────────────
    with tab_model:
        # Parameter table
        st.subheader("Fitted Parameters — posterior means (94% HDI)")
        rows = []
        for ch in channels:
            cfg = get_config(ch)
            rows.append({
                "Channel":      cfg["label"],
                "Group":        cfg["group"],
                "Input metric": media_col_map.get(ch, "—"),
                "Decay":        f"{params[f'{ch}__decay']:.3f}  [{params[f'{ch}__decay__lo']:.3f}, {params[f'{ch}__decay__hi']:.3f}]",
                "Sat. α":       f"{params[f'{ch}__alpha']:.3f}  [{params[f'{ch}__alpha__lo']:.3f}, {params[f'{ch}__alpha__hi']:.3f}]",
                "Half-sat K":   f"{params[f'{ch}__K']:.3f}  [{params[f'{ch}__K__lo']:.3f}, {params[f'{ch}__K__hi']:.3f}]",
                "Coefficient":  f"{params[f'{ch}__coef']:,.0f}",
            })
        st.dataframe(pd.DataFrame(rows).set_index("Channel"), use_container_width=True)

        if control_cols:
            st.subheader("Control variable coefficients")
            ctrl_rows = []
            for cc in control_cols:
                vname = f"ctrl__{cc}__coef"
                ctrl_rows.append({"Variable": cc, "Coefficient": f"{params.get(vname, 0):,.1f}"})
            st.dataframe(pd.DataFrame(ctrl_rows).set_index("Variable"), use_container_width=True)

        st.plotly_chart(make_decomposition_chart(df, params, channels), use_container_width=True)
        st.plotly_chart(make_attribution_pie(df, params, channels, media_col_map),
                        use_container_width=True)

    # ─── TAB: RESPONSE CURVES ─────────────────────────────────────────────────
    with tab_curves:
        st.plotly_chart(make_response_grid(params, channels, current_weekly),
                        use_container_width=True)
        st.markdown("""
        **How to read:** Revenue contribution vs. media input for each tactic.
        **Red ×** = current spend level. The curve flattens due to Hill saturation (diminishing returns).
        """)
        st.plotly_chart(make_mroi_grid(params, channels, current_weekly, current_weekly),
                        use_container_width=True)
        st.markdown("""
        **Marginal ROI** = extra revenue per additional unit of media input.
        Where MROI falls below 1× the channel is generating less than a dollar per dollar spent.
        """)

    # ─── TAB: BUDGET OPTIMIZER ────────────────────────────────────────────────
    with tab_opt:
        cur_pred = predict_total_sales(current_weekly, params, channels, n_weeks_sim)

        run_opt = st.button("🚀 Optimize Budget", type="primary", use_container_width=True)

        if run_opt or "opt_result" in st.session_state:
            if run_opt:
                min_alloc = {ch: (min_pct / 100) * (total_budget / n_weeks_sim)
                             for ch in channels}
                max_alloc = {ch: (max_pct / 100) * (total_budget / n_weeks_sim)
                             for ch in channels}
                with st.spinner("Optimizing allocation…"):
                    result = optimize_budget(
                        total_budget=total_budget, params=params,
                        channels=channels,
                        min_alloc=min_alloc, max_alloc=max_alloc,
                        n_weeks=n_weeks_sim,
                    )
                # Store current contributions for waterfall
                cur_contrib = {}
                for ch in channels:
                    col = media_col_map.get(ch, f"{ch}_spend")
                    x   = df[col].values if col in df.columns else np.zeros(len(df))
                    cur_contrib[ch] = channel_response(
                        np.full(n_weeks_sim, current_weekly[ch]),
                        params[f"{ch}__coef"], params[f"{ch}__decay"],
                        params[f"{ch}__alpha"], params[f"{ch}__K"],
                        params[f"{ch}__x_max"],
                    ).sum()
                result["cur_contrib"] = cur_contrib
                st.session_state["opt_result"]  = result
                st.session_state["opt_channels"] = channels

            result = st.session_state["opt_result"]
            opt_annual  = result["annual_allocation"]
            opt_weekly  = result["weekly_allocation"]
            opt_sales   = result["total_predicted_sales"]
            lift_pct    = (opt_sales - cur_pred) / cur_pred * 100

            # ── KPI row
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Budget",          fmt_currency(total_budget))
            c2.metric("Current Revenue", fmt_currency(cur_pred))
            c3.metric("Optimized Rev.",  fmt_currency(opt_sales), delta=f"+{lift_pct:.1f}%")
            c4.metric("Incremental",     fmt_currency(opt_sales - cur_pred))
            c5.metric("Lift %",          f"{lift_pct:.2f}%")

            st.markdown("---")

            # ── Allocation table
            rows = []
            for ch in channels:
                cfg = get_config(ch)
                cur_ann  = current_annual.get(ch, 0)
                opt_ann  = opt_annual.get(ch, 0)
                rows.append({
                    "Channel":       cfg["label"],
                    "Group":         cfg["group"],
                    "Current ($)":   f"{cur_ann:,.0f}",
                    "Current (%)":   f"{cur_ann/total_budget*100:.1f}%",
                    "Optimized ($)": f"{opt_ann:,.0f}",
                    "Optimized (%)": f"{opt_ann/total_budget*100:.1f}%",
                    "Change ($)":    f"{opt_ann-cur_ann:+,.0f}",
                    "Avg ROI":       f"{result['roi_per_channel'].get(ch,0):.3f}×",
                })
            st.dataframe(pd.DataFrame(rows).set_index("Channel"), use_container_width=True)

            # ── Charts
            left, right = st.columns(2)
            with left:
                st.plotly_chart(make_allocation_bar(current_annual, opt_annual, channels),
                                use_container_width=True)
            with right:
                st.plotly_chart(make_waterfall(cur_pred, result, channels),
                                use_container_width=True)

            # ── MROI at optimal
            st.plotly_chart(make_mroi_grid(params, channels, current_weekly, opt_weekly),
                            use_container_width=True)

            # ── Download optimized plan
            plan_df = pd.DataFrame([{
                "channel":        ch,
                "label":          get_config(ch)["label"],
                "current_annual": current_annual.get(ch, 0),
                "optimized_annual": opt_annual.get(ch, 0),
                "change":         opt_annual.get(ch, 0) - current_annual.get(ch, 0),
                "roi":            result["roi_per_channel"].get(ch, 0),
            } for ch in channels])
            st.download_button(
                "⬇️ Download optimized plan CSV",
                data=plan_df.to_csv(index=False),
                file_name="optimized_budget_plan.csv",
                mime="text/csv",
            )

            if not result["converged"]:
                st.warning(f"Optimizer note: {result['message']}")
            else:
                st.success("Optimization converged.")

        else:
            st.info("Set your budget and constraints in the sidebar, then click **🚀 Optimize Budget** above.")

            # Preview current allocation
            preview_rows = []
            for ch in channels:
                cfg = get_config(ch)
                ann = current_annual.get(ch, 0)
                preview_rows.append({
                    "Channel": cfg["label"],
                    "Annual ($)": fmt_currency(ann),
                    "% of budget": f"{ann/total_budget*100:.1f}%",
                })
            st.dataframe(pd.DataFrame(preview_rows).set_index("Channel"),
                         use_container_width=True)
            st.metric("Predicted Revenue (current mix)", fmt_currency(cur_pred))

    # ─── TAB: FAQ ─────────────────────────────────────────────────────────────
    with tab_faq:
        render_faq()

    # ─── TAB: AI ASSISTANT ────────────────────────────────────────────────────
    with tab_chat:
        # Build context summary from current model state
        ctx_lines = [
            f"Channels: {', '.join(get_config(ch)['label'] for ch in channels)}",
            f"Data: {len(df)} weeks, avg revenue {fmt_currency(df['revenue'].mean())}",
        ]
        for ch in channels:
            ctx_lines.append(
                f"  {get_config(ch)['label']}: decay={params[f'{ch}__decay']:.2f}, "
                f"alpha={params[f'{ch}__alpha']:.2f}, K={params[f'{ch}__K']:.2f}, "
                f"coef={params[f'{ch}__coef']:,.0f}"
            )
        if "opt_result" in st.session_state:
            res = st.session_state["opt_result"]
            ctx_lines.append(f"Optimized revenue: {fmt_currency(res['total_predicted_sales'])}")
            for ch in channels:
                ctx_lines.append(
                    f"  {get_config(ch)['label']}: "
                    f"${res['annual_allocation'][ch]:,.0f}/yr, "
                    f"ROI={res['roi_per_channel'][ch]:.2f}x"
                )
        model_context = "\n".join(ctx_lines)
        render_chatbot(model_context)


# ─────────────────────────────────────────────────────────────────────────────
# FAQ
# ─────────────────────────────────────────────────────────────────────────────

FAQ_ITEMS = [
    ("What is a Marketing Mix Model (MMM)?",
     """A Marketing Mix Model is a statistical technique that quantifies the contribution of each
marketing channel (paid search, social, programmatic, etc.) to business outcomes like revenue.
It uses historical data to separate the effects of media spend, seasonality, and external factors,
letting you understand ROI per channel and optimize future budgets."""),

    ("What makes this model *Bayesian*?",
     """Instead of producing single point-estimates, Bayesian MMM produces **probability distributions**
over every parameter (decay, saturation curve shape, coefficient). This gives you credible intervals
(e.g., "we're 94% confident ROI is between 1.2× and 3.5×") rather than false precision.
Priors encode domain knowledge — e.g., paid search decays faster than programmatic display."""),

    ("What is Adstock?",
     """Adstock models the **carryover effect** of advertising: exposure today influences purchases
not just today but in future weeks too. This model uses geometric decay:

`adstock(t) = spend(t) + decay × adstock(t-1)`

A `decay` of 0.20 means 20% of last week's adstock carries forward — fast decay typical of
branded search. A `decay` of 0.50 (social media) means effects linger much longer."""),

    ("What is the Hill saturation curve?",
     """The Hill function models **diminishing returns**: doubling spend doesn't double revenue.

`Hill(x) = x^α / (x^α + K^α)`

- **α (alpha)**: shape. α > 1 gives an S-curve (slow start, then rapid growth, then plateau).
  α < 1 gives concave diminishing returns from the first dollar.
- **K**: the half-saturation point — the spend level at which you reach 50% of maximum response.

Channels with high K have room to scale; channels with low K are already near saturation."""),

    ("What is ADVI and why use it instead of MCMC?",
     """ADVI (Automatic Differentiation Variational Inference) approximates the posterior distribution
by fitting a simpler distribution (mean-field Gaussian) rather than sampling from it. It is
**10–100× faster** than NUTS (No-U-Turn Sampler) MCMC, making it practical for interactive use.
The trade-off is that credible intervals may be slightly narrower than true posteriors, but for
budget optimization the posterior means are equally reliable."""),

    ("How should I interpret ROI?",
     """ROI here is **revenue ROI**: total incremental revenue attributed to a channel divided by
its annual spend. An ROI of 2.5× means every $1 spent returned $2.50 in revenue.
Note this is *gross* revenue ROI — subtract product costs and margins to get profit ROI.
Channels with ROI < 1× are destroying value at current spend levels."""),

    ("What is Marginal ROI and why does it matter?",
     """Marginal ROI is the **incremental revenue from the next dollar** of spend — the derivative
of the response curve. Because of diminishing returns, marginal ROI falls as spend increases.
The optimizer equalizes marginal ROI across channels: you should keep shifting budget from
low-marginal-ROI channels to high-marginal-ROI channels until they equalize."""),

    ("How do I use my own data?",
     """Upload a CSV with:
- A **date** column (weekly frequency recommended)
- A **revenue** (or sales) column
- One or more **spend** columns per channel (e.g. `paid_search_google_branded_spend`)
- Optional: `_impressions` and `_clicks` columns per channel
- Optional: control variables (e.g. `geo_ai_visibility_pct`)

The app auto-detects columns. Use the sidebar to confirm the mapping before fitting.

**Supported channel groups in sample data:**
Search (Google/Bing branded & unbranded) · Social (Meta, TikTok, LinkedIn, Pinterest, Reddit, X) ·
Video (YouTube, CTV/OTT) · Programmatic (deepIntent, PulsePoint, DV360, Amazon DSP) · Email (CRM)"""),

    ("What do the Min/Max channel constraints do in the optimizer?",
     """They prevent the optimizer from recommending extreme allocations (e.g., 0% to one channel).
- **Min %**: floor — no channel gets less than this share of total budget
- **Max %**: ceiling — no channel gets more than this share

Start with Min=5%, Max=60% as reasonable guardrails, then adjust based on business constraints
like minimum brand presence requirements or channel capacity limits."""),

    ("How long does model fitting take?",
     """With Xcode/g++ installed (C compilation enabled): **~1–3 minutes** for 2 years of weekly data
and 6 channels, using 30,000 ADVI iterations. Results are cached — re-opening the app or
changing tabs is instant. Click **🔄 Re-fit model** in the sidebar to force a fresh fit."""),
]


def render_faq():
    st.markdown("""
    <div style="margin-bottom:1.5rem">
      <h2 style="font-size:1.3rem;font-weight:800;color:#0A1628;margin:0 0 0.25rem">
        Frequently Asked Questions
      </h2>
      <p style="color:#64748B;font-size:0.85rem;margin:0">
        Everything you need to know about Bayesian MMM, adstock, Hill saturation curves,
        and budget optimization.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Group questions into two columns
    left_items = FAQ_ITEMS[:len(FAQ_ITEMS)//2 + len(FAQ_ITEMS)%2]
    right_items = FAQ_ITEMS[len(FAQ_ITEMS)//2 + len(FAQ_ITEMS)%2:]

    col_l, col_r = st.columns(2, gap="medium")
    with col_l:
        for question, answer in left_items:
            with st.expander(question):
                st.markdown(answer)
    with col_r:
        for question, answer in right_items:
            with st.expander(question):
                st.markdown(answer)


# ─────────────────────────────────────────────────────────────────────────────
# AI ASSISTANT (Claude-powered chatbot)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert Marketing Mix Modeling (MMM) analyst assistant embedded in a
Bayesian MMM web application. You help users understand their model results, interpret parameters,
and make data-driven budget decisions.

You have access to the user's current model state (channels, fitted parameters, optimization results)
provided in each message. Use this context to give specific, actionable answers.

Keep answers concise but precise. Use numbers from the model context when relevant.
When discussing statistical concepts, explain them in plain business language.
Do not make up numbers that aren't in the context."""


def render_chatbot(model_context: str):
    st.markdown("""
    <div style="margin-bottom:1.5rem">
      <h2 style="font-size:1.3rem;font-weight:800;color:#0A1628;margin:0 0 0.25rem">
        AI Assistant
      </h2>
      <p style="color:#64748B;font-size:0.85rem;margin:0">
        Ask Claude questions about your model results in plain language.
        Your fitted parameters and optimization results are automatically included as context.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # API key input
    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        value=os.environ.get("ANTHROPIC_API_KEY", ""),
        help="Get your key at console.anthropic.com. It stays in your browser session only.",
        placeholder="sk-ant-...",
    )

    if not api_key:
        st.info("Enter your Anthropic API key above to enable the AI assistant.")
        st.markdown("""
**What you can ask:**
- *"Which channel has the highest ROI?"*
- *"Is paid social meta near saturation?"*
- *"Why does the optimizer recommend cutting Reddit spend?"*
- *"Explain the decay parameter for Google Branded."*
- *"How should I interpret the alpha value for Meta?"*
""")
        return

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    # Display history
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask about your MMM results…"):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Build message with model context injected
        messages_to_send = []
        for m in st.session_state.chat_messages[:-1]:
            messages_to_send.append({"role": m["role"], "content": m["content"]})
        # Append current message with context
        messages_to_send.append({
            "role": "user",
            "content": f"[Current model context]\n{model_context}\n\n[User question]\n{prompt}",
        })

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    import anthropic
                    client = anthropic.Anthropic(api_key=api_key)
                    response = client.messages.create(
                        model="claude-opus-4-6",
                        max_tokens=1024,
                        system=SYSTEM_PROMPT,
                        messages=messages_to_send,
                    )
                    reply = response.content[0].text
                except Exception as e:
                    reply = f"⚠️ Error: {e}"

            st.markdown(reply)
            st.session_state.chat_messages.append({"role": "assistant", "content": reply})

    if st.session_state.get("chat_messages"):
        if st.button("🗑️ Clear chat", use_container_width=False):
            st.session_state.chat_messages = []
            st.rerun()


def render_footer():
    st.markdown("""
    <div class="klick-footer">
      <strong style="color:#475569">Klick Health MMM Platform</strong> &nbsp;·&nbsp;
      Bayesian Marketing Mix Model &nbsp;·&nbsp;
      Built with PyMC · Streamlit · Plotly
      <br><span style="color:#CBD5E1">© 2025 Klick Health. For internal use only.</span>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
    render_footer()
