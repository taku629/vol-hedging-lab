# vol-hedging-lab

**Stochastic volatility calibration (SABR & Heston), discrete-time dynamic Delta / Delta-Vega / Delta-Gamma-Vega hedging under transaction costs, and 2nd-order Taylor-series Greeks P&L Explain.**

## Modules

| Module | What it implements |
|---|---|
| `volhedge.bs` | Black-Scholes-Merton pricing, analytic 1st & 2nd order Greeks (`delta`, `gamma`, `vega`, `theta`, `vanna`, `volga`, `charm`), Brent IV inversion. |
| `volhedge.sabr` | Hagan et al. (2002) SABR implied volatility, least-squares smile calibration, and **Bartlett SABR-adjusted Delta** accounting for smile backbone shift. |
| `volhedge.heston` | **Little Heston Trap** (Albrecher et al. 2007) Gauss-Legendre Fourier pricer, multi-expiry IV surface calibration, Feller check, and Full-Truncation Euler correlated path simulator. |
| `volhedge.hedging` | Discrete-time dynamic hedging under Heston stochastic vol & proportional transaction costs (`delta`, Whalley-Wilmott `delta_band`, `delta_vega`, 2-option `delta_gamma_vega`), plus daily **Greeks P&L Explain** (`Delta + Gamma + Theta + Vega + Vanna + Volga + Unexplained`). |

## Verified Results (`seed=42`, 1,000 Heston paths)

Reproduce all tables and figures:

```bash
volhedge run --paths 1000 --seed 42 --figures-dir docs/figures --out results
```

### 1. SABR & Heston Implied Volatility Calibration

- **SABR (3M slice, $\beta=0.5$)**: $\alpha=1.9461, \rho=-0.636, \nu=0.706$, RMSE `17.83 bps`
  - ATM Call Delta: BS `0.5600` vs **Bartlett SABR Delta `0.5067`** (negative spot-vol correlation reduces hedge ratio)
- **Heston (3M / 6M / 1Y surface)**: $\kappa=2.20, \theta=0.0451, \xi=0.450, \rho=-0.650, v_0=0.0400$, **RMSE `1.53 bps`**

![SABR and Heston Smile](docs/figures/sabr_heston_smile.svg)

### 2. Dynamic Hedging under Stochastic Volatility & Transaction Costs

| Strategy | Mean P&L ($) | Hedging Error Std ($) | Error (% Prem) | 95% CVaR ($) | Mean TC ($) | Turnover (sh) |
|---|---:|---:|---:|---:|---:|---:|
| `delta` | -0.001 | 1.019 | 22.7% | -2.234 | 0.060 | 3.00 |
| `delta_band` (Whalley-Wilmott) | +0.023 | 1.113 | 24.8% | -2.556 | **0.034 (-43%)** | 1.69 |
| `delta_vega` | -0.201 | 0.510 | 11.4% | **-1.298** | 0.093 | 2.56 |
| `delta_gamma_vega` (2-option) | -0.641 | **0.371 (-64%)** | **8.3%** | -1.613 | 0.155 | 2.52 |

![Hedging Error Distribution](docs/figures/hedging_error_dist.svg)

### 3. Taylor-Series Greeks P&L Explain

Decomposing daily $\Delta V_t$ into `Delta + Gamma + Theta + Vega + Vanna + Volga` achieves **$R^2 = 0.99993$** (`0.82%` RMS unexplained residual) on a stochastic volatility path.

![Greeks PnL Explain](docs/figures/greeks_pnl_explain.svg)

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -v
volhedge run --paths 1000 --seed 42 --figures-dir docs/figures --out results
```
