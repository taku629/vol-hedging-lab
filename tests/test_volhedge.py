"""Unit and numerical tests for BSM Greeks, SABR/Heston calibration, dynamic hedging, and P&L Explain."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from volhedge.bs import bs_greeks, bs_price, implied_vol
from volhedge.exotics import compare_exotics_heston_vs_bsm
from volhedge.hedging import HedgingConfig, compute_greeks_pnl_explain, run_dynamic_hedging
from volhedge.heston import HestonParams, calibrate_heston, heston_price, simulate_heston_paths
from volhedge.local_vol import compute_dupire_surface
from volhedge.market_data import calibrate_real_surface
from volhedge.sabr import SABRParams, calibrate_sabr, sabr_bartlett_delta, sabr_implied_vol


def test_bs_put_call_parity_greeks_and_iv_inversion() -> None:
    s, k, tau, r, sig = 100.0, 105.0, 0.5, 0.04, 0.25
    c = bs_price(s, k, tau, r, sig, "call")
    p = bs_price(s, k, tau, r, sig, "put")
    assert np.isclose(c - p, s - k * np.exp(-r * tau), atol=1e-10)
    assert np.isclose(implied_vol(c, s, k, tau, r, "call"), sig, atol=1e-8)

    # Verify analytic Delta, Gamma, Vega, Vanna, Volga against central finite differences
    g = bs_greeks(s, k, tau, r, sig, "call")
    eps_s = 1e-3
    eps_v = 1e-4
    fd_delta = (bs_price(s + eps_s, k, tau, r, sig) - bs_price(s - eps_s, k, tau, r, sig)) / (2 * eps_s)
    fd_gamma = (bs_price(s + eps_s, k, tau, r, sig) - 2 * c + bs_price(s - eps_s, k, tau, r, sig)) / (eps_s**2)
    fd_vega = (bs_price(s, k, tau, r, sig + eps_v) - bs_price(s, k, tau, r, sig - eps_v)) / (2 * eps_v)
    fd_vanna = (
        bs_greeks(s, k, tau, r, sig + eps_v).delta - bs_greeks(s, k, tau, r, sig - eps_v).delta
    ) / (2 * eps_v)
    fd_volga = (
        bs_greeks(s, k, tau, r, sig + eps_v).vega - bs_greeks(s, k, tau, r, sig - eps_v).vega
    ) / (2 * eps_v)

    assert np.isclose(g.delta, fd_delta, rtol=1e-5)
    assert np.isclose(g.gamma, fd_gamma, rtol=1e-4)
    assert np.isclose(g.vega, fd_vega, rtol=1e-5)
    assert np.isclose(g.vanna, fd_vanna, rtol=1e-4)
    assert np.isclose(g.volga, fd_volga, rtol=1e-4)


def test_sabr_calibration_and_bartlett_delta_skew() -> None:
    fwd, tau = 100.0, 0.5
    true_p = SABRParams(alpha=2.2, beta=0.5, rho=-0.45, nu=0.55)
    strikes = np.linspace(80.0, 120.0, 11)
    vols = np.array([sabr_implied_vol(fwd, float(k), tau, true_p) for k in strikes])

    cal = calibrate_sabr(fwd, strikes, vols, tau=tau, beta=0.5)
    assert cal.rmse_vol_bps < 0.5
    assert abs(cal.params.rho - true_p.rho) < 1e-2

    # Negative rho implies Bartlett Delta < BS Delta for ATM call
    bs_d, bart_d = sabr_bartlett_delta(100.0, 100.0, tau, 0.0, true_p, "call")
    assert bart_d < bs_d


def test_heston_matches_bs_when_vol_of_vol_near_zero_and_calibrates() -> None:
    s, k, tau, r = 100.0, 100.0, 0.5, 0.03
    sig = 0.22
    flat_h = HestonParams(kappa=2.0, theta=sig**2, xi=1e-4, rho=0.0, v0=sig**2)
    h_px = heston_price(s, k, tau, r, flat_h, "call")
    b_px = bs_price(s, k, tau, r, sig, "call")
    assert np.isclose(h_px, b_px, atol=1e-4)

    # Multi-expiry calibration recovery
    true_h = HestonParams(kappa=2.5, theta=0.04, xi=0.35, rho=-0.6, v0=0.04)
    strikes = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
    taus = np.array([0.25, 0.75])
    mkt = np.array(
        [
            [implied_vol(heston_price(s, float(kk), float(tt), r, true_h), s, float(kk), float(tt), r) for kk in strikes]
            for tt in taus
        ]
    )
    cal = calibrate_heston(s, r, strikes, taus, mkt)
    assert cal.rmse_vol_bps < 5.0


def test_dynamic_hedging_reduces_error_and_band_cuts_tc() -> None:
    params = HestonParams(kappa=2.0, theta=0.045, xi=0.45, rho=-0.65, v0=0.04)
    cfg = HedgingConfig(n_paths=300, n_steps=42, stock_tc_bps=3.0, seed=7)
    paths = simulate_heston_paths(cfg.spot0, cfg.tau, cfg.rate, params, cfg.n_paths, cfg.n_steps, cfg.seed)

    res_delta = run_dynamic_hedging(params, "delta", cfg, paths=paths)
    res_band = run_dynamic_hedging(params, "delta_band", cfg, paths=paths)
    res_dv = run_dynamic_hedging(params, "delta_vega", cfg, paths=paths)
    res_dgv = run_dynamic_hedging(params, "delta_gamma_vega", cfg, paths=paths)

    assert res_band.mean_tc_paid < res_delta.mean_tc_paid
    assert res_band.mean_turnover < res_delta.mean_turnover
    # Delta-Vega and Delta-Gamma-Vega hedging must substantially lower hedging error Std under Heston
    assert res_dv.std_pnl < res_delta.std_pnl
    assert res_dgv.std_pnl < res_delta.std_pnl


def test_greeks_pnl_explain_captures_over_98_percent_variance() -> None:
    params = HestonParams(kappa=2.0, theta=0.04, xi=0.35, rho=-0.6, v0=0.04)
    paths = simulate_heston_paths(100.0, 0.25, 0.04, params, n_paths=5, n_steps=63, seed=11)
    exp = compute_greeks_pnl_explain(
        spot_path=paths.spot[0],
        vol_path=np.sqrt(paths.variance[0]),
        times=paths.times,
        strike=100.0,
        tau_total=0.25,
        rate=0.04,
        option_type="call",
    )
    assert exp.r_squared > 0.98
    assert np.allclose(exp.actual_dv, exp.explained_dv + exp.unexplained_dv, atol=1e-12)


def test_real_spy_surface_dupire_and_exotics() -> None:
    csv_path = Path(__file__).resolve().parents[1] / "data" / "spy_option_chain.csv"
    report = calibrate_real_surface(csv_path, sabr_beta=0.5)
    # Real SPY option chain should calibrate cleanly with negative spot-vol correlation
    assert report.heston.rmse_vol_bps < 200.0
    assert report.heston.params.rho < -0.2
    for res in report.sabr_by_expiry.values():
        assert res.rmse_vol_bps < 100.0

    # Dupire local volatility surface from calibrated Heston must be arbitrage-free
    surf = compute_dupire_surface(
        spot=report.data.spot,
        rate=report.data.rate,
        params=report.heston.params,
        strikes=np.linspace(0.90 * report.data.spot, 1.10 * report.data.spot, 9),
        taus=np.array([0.20, 0.50, 0.80]),
        div=report.data.div,
    )
    assert surf.butterfly_violations == 0
    assert surf.calendar_violations == 0
    assert np.all(np.isfinite(surf.local_vol))

    # Exotic pricing under Heston vs BSM produces positive, finite prices with tight MC SE
    exotics = compare_exotics_heston_vs_bsm(
        spot=100.0,
        strike=100.0,
        tau=0.50,
        rate=0.04,
        params=HestonParams(kappa=2.2, theta=0.045, xi=0.50, rho=-0.70, v0=0.04),
        n_paths=4000,
        n_steps=63,
        seed=42,
    )
    assert len(exotics) == 3
    for ex in exotics:
        assert ex.heston_price > 0.0
        assert ex.bsm_price > 0.0
        assert ex.heston_se < 0.25
