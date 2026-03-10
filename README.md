# Bayesian Marketing Mix Model

## Setup

```bash
# Install dependencies (recommended: use a virtual env)
pip install -r requirements.txt

# ── Web app (recommended) ──
streamlit run app.py

# ── CLI script ──
python mmm.py
```

## What the model does

| Step | Description |
|------|-------------|
| **Adstock** | Geometric decay — media spend carries over to future weeks |
| **Saturation** | Hill curve — captures diminishing returns on spend |
| **Bayesian priors** | Regularise estimates; quantify uncertainty |
| **Posterior sampling** | NUTS sampler via PyMC (MCMC) |
| **Decomposition** | Breaks total sales into baseline + per-channel contributions |
| **ROI** | Revenue attributed per dollar spent, per channel |

## Model structure

```
sales ~ Normal(mu, sigma)

mu = intercept
   + tv_coef  * Hill(Adstock(tv_spend,  tv_decay),  tv_alpha, tv_K)
   + dig_coef * Hill(Adstock(digital,   dig_decay), dig_alpha, dig_K)
   + ooh_coef * Hill(Adstock(ooh_spend, ooh_decay), ooh_alpha, ooh_K)
```

## Priors

| Parameter | Prior | Rationale |
|-----------|-------|-----------|
| `*_decay` | Beta(3,3) or Beta(2,5) | Decay in [0,1]; digital fades faster |
| `*_alpha` | Gamma(3,1) | Shape param > 0; ~S-curve when > 1 |
| `*_K`     | Beta(2,2) | Half-saturation in normalised [0,1] space |
| `*_coef`  | HalfNormal(sales_std) | Non-negative contribution scale |
| `intercept` | HalfNormal(sales_mean) | Organic baseline |

## Outputs

- `diagnostics.png` — posterior distributions + R-hat convergence
- `contributions.png` — stacked area chart + contribution pie
- `mmm_trace.nc` — full posterior trace (ArviZ NetCDF format)
- Terminal: ROI per channel
