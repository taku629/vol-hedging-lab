# vol-hedging-lab

**Stochastic volatility calibration (SABR & Heston), discrete-time dynamic Delta / Delta-Vega / Delta-Gamma-Vega hedging under transaction costs, and 2nd-order Taylor-series Greeks P&L Explain.**

## Modules

| Module | What it implements |
|---|---|
| `volhedge.bs` | Black-Scholes-Merton pricing, analytic 1st & 2nd order Greeks (`delta`, `gamma`, `vega`, `theta`, `vanna`, `volga`, `charm`), Brent IV inversion. |
| `volhedge.sabr` | Hagan et al. (2002) SABR implied volatility, least-squares smile calibration, and **Bartlett SABR-adjusted Delta** accounting for smile backbone shift. |
| `volhedge.heston` | **Little Heston Trap** (Albrecher et al. 2007) Gauss-Legendre Fourier pricer, multi-expiry IV surface calibration, Feller check, and Full-Truncation Euler correlated path simulator. |
| `volhedge.hedging` | Discrete-time dynamic hedging under Heston stochastic vol & proportional transaction costs (`delta`, Whalley-Wilmott `delta_band`, `delta_vega`, 2-option `delta_gamma_vega`), plus daily **Greeks P&L Explain** (`Delta + Gamma + Theta + Vega + Vanna + Volga + Unexplained`). |
| `volhedge.market_data` | Real SPY option chain loader (`data/spy_option_chain.csv`, 60 OTM quotes across 4 expiries) with per-expiry SABR and global 5-parameter Heston calibration. |
| `volhedge.local_vol` | **Dupire (1994) Local Volatility** surface extraction and **Breeden-Litzenberger** risk-neutral density with explicit butterfly & calendar no-arbitrage checks. |
| `volhedge.exotics` | Path-dependent exotic pricing (**Down-and-Out Call**, **Up-and-Out Call**, **Arithmetic Asian Call**) under calibrated Heston vs ATM-matched flat-vol BSM with European control variates. |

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

### 4. Real SPY Option Chain Calibration, Dupire Local Vol & Exotics

Reproduce on the included real SPY snapshot (`data/spy_option_chain.csv`, `2026-12-23`, Spot `$732.85`, 60 liquid OTM quotes across 30d/58d/86d/176d):

```bash
volhedge real-surface --csv data/spy_option_chain.csv --paths 6000 --seed 42 --figures-dir docs/figures --out results
```

- **Per-Expiry SABR ($\beta=0.5$)**: RMSE `19.1–28.6 bps` across all 4 expiries, capturing equity skew ($\rho \in [-0.80, -0.62]$) and vol-of-vol term decay ($\nu: 2.89 \to 0.92$).
- **Global Heston**: $\kappa=8.76, \theta=0.0433, \xi=1.576, \rho=-0.665, v_0=0.0148$, **Global RMSE `53.5 bps`** across 60 options.
- **Exotic Pricing Impact (6M ATM SPY, Heston vs ATM-matched BSM)**:
  - **Up-and-Out Call ($B=120\%$)**: Heston `$33.62` vs BSM `$20.00` (**`+$13.63`** — negative spot-vol correlation suppresses upside vol and lowers upside knock-out probability)
  - **Down-and-Out Call ($B=85\%$)**: Heston `$40.05` vs BSM `$40.91` (`-$0.86`)
  - **Arithmetic Asian Call**: Heston `$21.62` vs BSM `$23.31` (`-$1.69`)

![SPY Real Surface](docs/figures/spy_real_surface.svg)
![Dupire Local Vol](docs/figures/dupire_local_vol.svg)

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -v
volhedge run --paths 1000 --seed 42 --figures-dir docs/figures --out results
```
