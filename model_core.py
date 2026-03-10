"""
model_core.py — Dynamic Bayesian MMM engine
Supports any number of channels/tactics, multiple metrics per channel,
and exogenous control variables (e.g. GEO/AI visibility).
"""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.optimize import minimize
import warnings

warnings.filterwarnings("ignore")

# ── Tactic registry ───────────────────────────────────────────────────────────
# Informative priors per channel type based on marketing knowledge.
# decay: Beta(a,b)  — mean = a/(a+b)
# alpha: Gamma(a,b) — mean = a/b   (>1 → S-shape, <1 → concave)

TACTIC_CONFIGS = {
    # ── Paid Search ───────────────────────────────────────────────────────────
    "paid_search_google_branded": {
        "label": "Search: Google Branded",
        "group": "Paid Search",
        "color": "#4285F4",
        "decay_prior": (2, 8),    # mean ~0.20 — fast decay, immediate intent
        "alpha_prior": (2, 1.5),  # mean ~1.3
    },
    "paid_search_google_unbranded": {
        "label": "Search: Google Unbranded",
        "group": "Paid Search",
        "color": "#34A853",
        "decay_prior": (2, 5),    # mean ~0.29
        "alpha_prior": (2, 1),
    },
    "paid_search_bing_branded": {
        "label": "Search: Bing Branded",
        "group": "Paid Search",
        "color": "#00897B",
        "decay_prior": (2, 8),    # mean ~0.20 — similar to Google branded
        "alpha_prior": (2, 1.5),
    },
    "paid_search_bing_unbranded": {
        "label": "Search: Bing Unbranded",
        "group": "Paid Search",
        "color": "#00ACC1",
        "decay_prior": (2, 5),    # mean ~0.29
        "alpha_prior": (2, 1),
    },
    # ── Paid Social ───────────────────────────────────────────────────────────
    "paid_social_meta": {
        "label": "Social: Meta",
        "group": "Paid Social",
        "color": "#1877F2",
        "decay_prior": (3, 3),    # mean 0.50
        "alpha_prior": (3, 1),
    },
    "paid_social_tiktok": {
        "label": "Social: TikTok",
        "group": "Paid Social",
        "color": "#010101",
        "decay_prior": (3, 3),    # mean 0.50 — awareness heavy, moderate decay
        "alpha_prior": (3, 1),
    },
    "paid_social_linkedin": {
        "label": "Social: LinkedIn",
        "group": "Paid Social",
        "color": "#0A66C2",
        "decay_prior": (4, 4),    # mean 0.50 — B2B, longer consideration cycle
        "alpha_prior": (2, 1),
    },
    "paid_social_pinterest": {
        "label": "Social: Pinterest",
        "group": "Paid Social",
        "color": "#E60023",
        "decay_prior": (3, 4),    # mean ~0.43 — discovery/intent
        "alpha_prior": (2, 1),
    },
    "paid_social_reddit": {
        "label": "Social: Reddit",
        "group": "Paid Social",
        "color": "#FF4500",
        "decay_prior": (3, 4),    # mean 0.43
        "alpha_prior": (3, 1),
    },
    "paid_social_x": {
        "label": "Social: X (Twitter)",
        "group": "Paid Social",
        "color": "#14171A",
        "decay_prior": (3, 4),    # mean ~0.43
        "alpha_prior": (3, 1),
    },
    # ── Video ─────────────────────────────────────────────────────────────────
    "video_youtube": {
        "label": "Video: YouTube",
        "group": "Video",
        "color": "#FF0000",
        "decay_prior": (4, 3),    # mean ~0.57 — video lingers longer
        "alpha_prior": (3, 1),
    },
    "video_ctv": {
        "label": "Video: CTV/OTT",
        "group": "Video",
        "color": "#9C27B0",
        "decay_prior": (5, 4),    # mean ~0.56 — brand awareness, long decay
        "alpha_prior": (3, 1),
    },
    # ── Programmatic ──────────────────────────────────────────────────────────
    "programmatic_deepintent": {
        "label": "Prog: deepIntent",
        "group": "Programmatic",
        "color": "#8B5CF6",
        "decay_prior": (2, 4),    # mean 0.33
        "alpha_prior": (2, 1),
    },
    "programmatic_pulsepoint": {
        "label": "Prog: PulsePoint",
        "group": "Programmatic",
        "color": "#EC4899",
        "decay_prior": (2, 4),
        "alpha_prior": (2, 1),
    },
    "programmatic_dv360": {
        "label": "Prog: DV360",
        "group": "Programmatic",
        "color": "#F97316",
        "decay_prior": (3, 4),    # mean ~0.43 — Google display/video 360
        "alpha_prior": (2, 1),
    },
    "programmatic_amazon_dsp": {
        "label": "Prog: Amazon DSP",
        "group": "Programmatic",
        "color": "#FF9900",
        "decay_prior": (2, 5),    # mean ~0.29 — purchase-intent audiences
        "alpha_prior": (2, 1),
    },
    # ── Email / CRM ───────────────────────────────────────────────────────────
    "email_crm": {
        "label": "Email: CRM",
        "group": "Email",
        "color": "#22C55E",
        "decay_prior": (2, 8),    # mean ~0.20 — fast decay, direct response
        "alpha_prior": (2, 1.5),
    },
}

DEFAULT_CONFIG = {
    "label": None,   # filled dynamically
    "group": "Other",
    "color": "#94A3B8",
    "decay_prior": (3, 3),
    "alpha_prior": (3, 1),
}

# Control (non-optimizable) variable metadata
CONTROL_META = {
    "geo_generative_engine_optimization_ai_visibility_pct": {
        "label": "GEO: AI Visibility %",
        "color": "#F59E0B",
    },
}


def get_config(ch: str) -> dict:
    cfg = TACTIC_CONFIGS.get(ch, DEFAULT_CONFIG).copy()
    if cfg["label"] is None:
        cfg["label"] = ch.replace("_", " ").title()
    return cfg


# ── Numpy transforms ──────────────────────────────────────────────────────────

def adstock_np(x: np.ndarray, decay: float) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = x[i] + decay * out[i - 1]
    return out


def hill_np(x: np.ndarray, alpha: float, K: float) -> np.ndarray:
    xa = np.power(np.maximum(x, 0.0), alpha)
    return xa / (xa + K ** alpha + 1e-12)


def channel_response(spend: np.ndarray, coef: float, decay: float,
                     alpha: float, K: float, x_max: float) -> np.ndarray:
    x_n = spend / max(x_max, 1e-9)
    return coef * hill_np(adstock_np(x_n, decay), alpha, K)


# ── PyTensor transforms ───────────────────────────────────────────────────────

def adstock_pt(x, decay):
    """
    Geometric adstock via lower-triangular Toeplitz matrix multiplication.
    Avoids pt.scan so PyMC RNG updates are always tracked correctly.
    x     : 1-D tensor of length T
    decay : scalar tensor (PyMC RV)
    """
    T    = x.shape[0]
    idx  = pt.arange(T, dtype="float64")
    rows = idx.reshape((-1, 1))
    cols = idx.reshape((1, -1))
    # power_mat[i, j] = max(i - j, 0)  →  0 on and above diagonal
    powers    = pt.maximum(rows - cols, 0)
    mask      = pt.cast(rows >= cols, "float64")
    decay_mat = pt.pow(decay, powers) * mask   # [T × T]
    return pt.dot(decay_mat, x)


def hill_pt(x, alpha, K):
    xa = pt.power(pt.clip(x, 0, np.inf), alpha)
    return xa / (xa + K ** alpha + 1e-12)


# ── Sample data generation ────────────────────────────────────────────────────

def generate_sample_data(n_weeks: int = 104, seed: int = 42) -> pd.DataFrame:
    """
    Generate 2 years of realistic weekly data with:
      - 17 paid tactics across Search, Social, Video, Programmatic, Email
        (spend + impressions + clicks each)
      - GEO AI visibility % (control variable, growing over time)
      - revenue
    """
    rng = np.random.default_rng(seed)
    t   = np.arange(n_weeks)
    weeks = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")

    season = 1 + 0.20 * np.sin(2 * np.pi * t / 52) + 0.08 * np.sin(4 * np.pi * t / 52)

    # Weekly spend distributions
    spend_cfg = {
        # Paid Search
        "paid_search_google_branded":   dict(mu=np.log(12000), sigma=0.35),
        "paid_search_google_unbranded": dict(mu=np.log(28000), sigma=0.45),
        "paid_search_bing_branded":     dict(mu=np.log(3000),  sigma=0.38),
        "paid_search_bing_unbranded":   dict(mu=np.log(8000),  sigma=0.42),
        # Paid Social
        "paid_social_meta":             dict(mu=np.log(20000), sigma=0.55),
        "paid_social_tiktok":           dict(mu=np.log(10000), sigma=0.60),
        "paid_social_linkedin":         dict(mu=np.log(12000), sigma=0.45),
        "paid_social_pinterest":        dict(mu=np.log(5000),  sigma=0.50),
        "paid_social_reddit":           dict(mu=np.log(7000),  sigma=0.50),
        "paid_social_x":                dict(mu=np.log(4000),  sigma=0.55),
        # Video
        "video_youtube":                dict(mu=np.log(18000), sigma=0.50),
        "video_ctv":                    dict(mu=np.log(22000), sigma=0.45),
        # Programmatic
        "programmatic_deepintent":      dict(mu=np.log(14000), sigma=0.45),
        "programmatic_pulsepoint":      dict(mu=np.log(9000),  sigma=0.40),
        "programmatic_dv360":           dict(mu=np.log(15000), sigma=0.45),
        "programmatic_amazon_dsp":      dict(mu=np.log(11000), sigma=0.42),
        # Email
        "email_crm":                    dict(mu=np.log(2000),  sigma=0.30),
    }
    spends = {ch: rng.lognormal(v["mu"], v["sigma"], n_weeks)
              for ch, v in spend_cfg.items()}

    # True model params
    true_p = {
        # Paid Search
        "paid_search_google_branded":   dict(decay=0.20, alpha=1.4, K=0.40, coef=18000),
        "paid_search_google_unbranded": dict(decay=0.30, alpha=1.8, K=0.50, coef=12000),
        "paid_search_bing_branded":     dict(decay=0.22, alpha=1.3, K=0.40, coef=4500),
        "paid_search_bing_unbranded":   dict(decay=0.28, alpha=1.6, K=0.48, coef=3500),
        # Paid Social
        "paid_social_meta":             dict(decay=0.50, alpha=2.0, K=0.50, coef=9000),
        "paid_social_tiktok":           dict(decay=0.48, alpha=2.2, K=0.55, coef=5000),
        "paid_social_linkedin":         dict(decay=0.52, alpha=1.8, K=0.52, coef=6000),
        "paid_social_pinterest":        dict(decay=0.44, alpha=1.7, K=0.45, coef=3000),
        "paid_social_reddit":           dict(decay=0.45, alpha=1.8, K=0.42, coef=5500),
        "paid_social_x":                dict(decay=0.40, alpha=1.8, K=0.48, coef=2500),
        # Video
        "video_youtube":                dict(decay=0.58, alpha=2.2, K=0.55, coef=7000),
        "video_ctv":                    dict(decay=0.60, alpha=2.5, K=0.60, coef=5000),
        # Programmatic
        "programmatic_deepintent":      dict(decay=0.35, alpha=1.6, K=0.45, coef=7500),
        "programmatic_pulsepoint":      dict(decay=0.28, alpha=1.5, K=0.38, coef=4500),
        "programmatic_dv360":           dict(decay=0.42, alpha=1.6, K=0.50, coef=4000),
        "programmatic_amazon_dsp":      dict(decay=0.30, alpha=1.7, K=0.42, coef=5500),
        # Email
        "email_crm":                    dict(decay=0.18, alpha=1.4, K=0.35, coef=8000),
    }

    # GEO AI visibility: ~5% → ~42% over 2 years
    geo_trend = 5 + 37 * (t / (n_weeks - 1)) ** 1.3
    geo_pct   = np.clip(geo_trend + rng.normal(0, 1.5, n_weeks), 0, 100)

    # Revenue
    baseline = 90_000
    revenue  = baseline * season

    for ch, p in true_p.items():
        x_n = spends[ch] / spends[ch].max()
        revenue += p["coef"] * hill_np(adstock_np(x_n, p["decay"]), p["alpha"], p["K"])

    revenue += 15_000 * (geo_pct / 100)          # GEO linear effect
    revenue += rng.normal(0, 4_000, n_weeks)

    # CPM / CPC parameters for impressions & clicks
    media_meta = {
        # Paid Search (CPC model)
        "paid_search_google_branded":   dict(model="cpc", cpc=3.50, ctr=0.120),
        "paid_search_google_unbranded": dict(model="cpc", cpc=2.10, ctr=0.062),
        "paid_search_bing_branded":     dict(model="cpc", cpc=2.50, ctr=0.100),
        "paid_search_bing_unbranded":   dict(model="cpc", cpc=1.80, ctr=0.050),
        # Paid Social (CPM model)
        "paid_social_meta":             dict(model="cpm", cpm=10.5, ctr=0.0130),
        "paid_social_tiktok":           dict(model="cpm", cpm=8.0,  ctr=0.0150),
        "paid_social_linkedin":         dict(model="cpm", cpm=35.0, ctr=0.0040),
        "paid_social_pinterest":        dict(model="cpm", cpm=7.0,  ctr=0.0050),
        "paid_social_reddit":           dict(model="cpm", cpm=6.2,  ctr=0.0080),
        "paid_social_x":                dict(model="cpm", cpm=6.0,  ctr=0.0080),
        # Video (CPM model)
        "video_youtube":                dict(model="cpm", cpm=12.0, ctr=0.0050),
        "video_ctv":                    dict(model="cpm", cpm=25.0, ctr=0.0020),
        # Programmatic (CPM model)
        "programmatic_deepintent":      dict(model="cpm", cpm=19.0, ctr=0.0030),
        "programmatic_pulsepoint":      dict(model="cpm", cpm=13.5, ctr=0.0025),
        "programmatic_dv360":           dict(model="cpm", cpm=5.0,  ctr=0.0015),
        "programmatic_amazon_dsp":      dict(model="cpm", cpm=8.0,  ctr=0.0025),
        # Email (CPM model — cost per 1K emails sent)
        "email_crm":                    dict(model="cpm", cpm=0.5,  ctr=0.0250),
    }

    rows = []
    for i in range(n_weeks):
        row = {
            "week":    weeks[i],
            "revenue": round(float(np.maximum(revenue[i], 0)), 2),
        }
        for ch, mm in media_meta.items():
            sp = spends[ch][i]
            row[f"{ch}_spend"] = round(sp, 2)

            if mm["model"] == "cpc":
                clicks = int(sp / (mm["cpc"] * rng.uniform(0.85, 1.15)))
                imps   = int(clicks / (mm["ctr"] * rng.uniform(0.80, 1.20)))
            else:
                imps   = int(sp / (mm["cpm"] * rng.uniform(0.85, 1.15)) * 1000)
                clicks = int(imps * mm["ctr"] * rng.uniform(0.70, 1.30))

            row[f"{ch}_impressions"] = max(imps, 0)
            row[f"{ch}_clicks"]      = max(clicks, 0)

        row["geo_generative_engine_optimization_ai_visibility_pct"] = round(float(geo_pct[i]), 2)
        rows.append(row)

    return pd.DataFrame(rows)


# ── Build dynamic PyMC model ──────────────────────────────────────────────────

def build_model(df: pd.DataFrame,
                channels: list,
                media_col_map: dict,
                control_cols: list | None = None) -> pm.Model:
    """
    Parameters
    ----------
    df            : DataFrame with at minimum 'revenue' column
    channels      : ordered list of channel IDs included in the model
    media_col_map : {channel_id: column_name}  (the metric to use per channel)
    control_cols  : column names for exogenous controls (linear effect)
    """
    sales = df["revenue"].values.astype(float)

    with pm.Model() as model:
        intercept = pm.HalfNormal("intercept", sigma=float(np.median(sales)))
        mu        = intercept * pt.ones(len(sales))

        for ch in channels:
            cfg   = get_config(ch)
            col   = media_col_map[ch]
            x_raw = df[col].values.astype(float)
            x_max = float(x_raw.max()) or 1.0
            x_n   = pt.as_tensor_variable((x_raw / x_max).astype("float64"))

            da, db = cfg["decay_prior"]
            aa, ab = cfg["alpha_prior"]

            decay = pm.Beta(  f"{ch}__decay", alpha=da, beta=db)
            alpha = pm.Gamma( f"{ch}__alpha", alpha=aa, beta=ab)
            K     = pm.Beta(  f"{ch}__K",     alpha=2,  beta=2)
            coef  = pm.HalfNormal(f"{ch}__coef", sigma=float(np.std(sales)))

            x_ads = adstock_pt(x_n, decay)
            x_sat = hill_pt(x_ads, alpha, K)
            mu    = mu + coef * x_sat

        for col in (control_cols or []):
            x_c   = df[col].values.astype(float)
            x_c_n = pt.as_tensor_variable((x_c / (x_c.max() or 1.0)).astype("float64"))
            coef_c = pm.Normal(f"ctrl__{col}__coef", mu=0, sigma=float(np.std(sales)))
            mu     = mu + coef_c * x_c_n

        sigma_obs = pm.HalfNormal("sigma_obs", sigma=float(np.std(sales)))
        pm.Normal("revenue_obs", mu=mu, sigma=sigma_obs, observed=sales)

    return model


# ── Extract posterior params ──────────────────────────────────────────────────

def extract_params(trace, df: pd.DataFrame,
                   channels: list,
                   media_col_map: dict,
                   control_cols: list | None = None) -> dict:
    post = trace.posterior
    p = {"intercept": float(post["intercept"].values.mean())}

    for ch in channels:
        col = media_col_map[ch]
        p[f"{ch}__x_max"] = float(df[col].values.max()) or 1.0
        for key in ["decay", "alpha", "K", "coef"]:
            vname = f"{ch}__{key}"
            vals  = post[vname].values.flatten()
            p[vname]            = float(vals.mean())
            p[f"{vname}__lo"]   = float(np.percentile(vals, 3))
            p[f"{vname}__hi"]   = float(np.percentile(vals, 97))

    for col in (control_cols or []):
        vname = f"ctrl__{col}__coef"
        p[vname] = float(post[vname].values.mean())

    return p


# ── Response / marginal ROI curves ────────────────────────────────────────────

def response_curve(ch: str, params: dict, n_points: int = 250):
    x_max = params[f"{ch}__x_max"]
    grid  = np.linspace(0, x_max * 2, n_points)
    x_n   = grid / x_max
    rev   = params[f"{ch}__coef"] * hill_np(x_n, params[f"{ch}__alpha"], params[f"{ch}__K"])
    return grid, rev


def marginal_roi_curve(ch: str, params: dict, n_points: int = 250):
    grid, rev = response_curve(ch, params, n_points + 1)
    ds   = grid[1] - grid[0]
    mroi = np.diff(rev) / (ds + 1e-12)
    return grid[:-1], mroi


# ── Budget optimizer ──────────────────────────────────────────────────────────

def predict_total_sales(weekly_budgets: dict, params: dict,
                        channels: list, n_weeks: int = 52) -> float:
    total = params["intercept"] * n_weeks
    for ch in channels:
        spend_vec = np.full(n_weeks, weekly_budgets[ch])
        total += channel_response(
            spend_vec,
            params[f"{ch}__coef"],
            params[f"{ch}__decay"],
            params[f"{ch}__alpha"],
            params[f"{ch}__K"],
            params[f"{ch}__x_max"],
        ).sum()
    return total


def optimize_budget(total_budget: float, params: dict, channels: list,
                    min_alloc: dict | None = None,
                    max_alloc: dict | None = None,
                    n_weeks: int = 52) -> dict:
    """
    Maximise predicted sales subject to total weekly spend == total_budget / n_weeks.
    min_alloc / max_alloc: {channel: weekly_$_limit}
    """
    weekly_total = total_budget / n_weeks
    n = len(channels)

    def neg_sales(x):
        budgets = {ch: float(x[i]) for i, ch in enumerate(channels)}
        return -predict_total_sales(budgets, params, channels, n_weeks)

    x0 = np.full(n, weekly_total / n)

    bounds = []
    for ch in channels:
        lo = float((min_alloc or {}).get(ch, 0.0))
        hi = float((max_alloc or {}).get(ch, weekly_total))
        bounds.append((lo, min(hi, weekly_total)))

    constraints = [{"type": "eq", "fun": lambda x: x.sum() - weekly_total}]

    result = minimize(neg_sales, x0, method="SLSQP", bounds=bounds,
                      constraints=constraints,
                      options={"ftol": 1e-10, "maxiter": 3000})

    opt_weekly = {ch: float(result.x[i]) for i, ch in enumerate(channels)}
    opt_annual = {ch: v * n_weeks for ch, v in opt_weekly.items()}

    contrib = {}
    for ch in channels:
        spend_vec = np.full(n_weeks, opt_weekly[ch])
        contrib[ch] = channel_response(
            spend_vec,
            params[f"{ch}__coef"],
            params[f"{ch}__decay"],
            params[f"{ch}__alpha"],
            params[f"{ch}__K"],
            params[f"{ch}__x_max"],
        ).sum()

    roi = {
        ch: contrib[ch] / opt_annual[ch] if opt_annual[ch] > 1e-6 else 0.0
        for ch in channels
    }

    return {
        "weekly_allocation":     opt_weekly,
        "annual_allocation":     opt_annual,
        "channel_contribution":  contrib,
        "roi_per_channel":       roi,
        "total_predicted_sales": float(-result.fun),
        "converged":             bool(result.success),
        "message":               result.message,
    }
