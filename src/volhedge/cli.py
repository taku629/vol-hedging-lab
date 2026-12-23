"""Command-line interface for vol-hedging-lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from volhedge.bs import implied_vol
from volhedge.exotics import compare_exotics_heston_vs_bsm
from volhedge.hedging import (
    HedgeStrategy,
    HedgingConfig,
    compute_greeks_pnl_explain,
    run_dynamic_hedging,
)
from volhedge.heston import (
    HestonParams,
    calibrate_heston,
    heston_price,
    simulate_heston_paths,
)
from volhedge.local_vol import compute_dupire_surface
from volhedge.market_data import calibrate_real_surface
from volhedge.plots import (
    plot_dupire_local_vol,
    plot_greeks_pnl_explain,
    plot_hedging_error_dist,
    plot_sabr_heston_smile,
    plot_spy_real_surface,
)
from volhedge.sabr import calibrate_sabr, sabr_bartlett_delta


def _cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    spot = 100.0
    rate = 0.04
    true_heston = HestonParams(kappa=2.2, theta=0.045, xi=0.45, rho=-0.65, v0=0.04)

    # 1. Generate synthetic market IV surface from true Heston + tiny 2bps quote noise
    rng = np.random.default_rng(args.seed)
    strikes = np.linspace(80.0, 120.0, 9)
    taus = np.array([0.25, 0.50, 1.00])
    market_vols = np.empty((len(taus), len(strikes)), dtype=float)
    for i, tau in enumerate(taus):
        for j, k in enumerate(strikes):
            px = heston_price(spot, float(k), float(tau), rate, true_heston, "call")
            market_vols[i, j] = implied_vol(px, spot, float(k), float(tau), rate, "call") + rng.normal(0.0, 0.0002)

    # 2. Calibrate SABR (3M slice) and Heston (full surface)
    fwd_3m = spot * np.exp(rate * taus[0])
    sabr_cal = calibrate_sabr(fwd_3m, strikes, market_vols[0], tau=float(taus[0]), beta=0.5)
    heston_cal = calibrate_heston(spot, rate, strikes, taus, market_vols)
    bs_d, bart_d = sabr_bartlett_delta(spot, 100.0, float(taus[0]), rate, sabr_cal.params, "call")

    print("=== vol-hedging-lab Summary ===")
    print(
        f"SABR (3M, beta=0.5): alpha={sabr_cal.params.alpha:.4f}, rho={sabr_cal.params.rho:+.3f}, "
        f"nu={sabr_cal.params.nu:.3f} | RMSE={sabr_cal.rmse_vol_bps:.2f} bps | "
        f"ATM Delta: BS={bs_d:.4f} vs Bartlett={bart_d:.4f}"
    )
    print(
        f"Heston (3M/6M/1Y): kappa={heston_cal.params.kappa:.2f}, theta={heston_cal.params.theta:.4f}, "
        f"xi={heston_cal.params.xi:.3f}, rho={heston_cal.params.rho:+.3f}, v0={heston_cal.params.v0:.4f} | "
        f"RMSE={heston_cal.rmse_vol_bps:.2f} bps | Feller={heston_cal.feller_satisfied}"
    )

    # 3. Dynamic hedging comparison on shared Heston paths
    h_cfg = HedgingConfig(n_paths=args.paths, seed=args.seed)
    paths = simulate_heston_paths(
        spot0=h_cfg.spot0,
        tau=h_cfg.tau,
        rate=h_cfg.rate,
        params=heston_cal.params,
        n_paths=h_cfg.n_paths,
        n_steps=h_cfg.n_steps,
        seed=h_cfg.seed,
    )
    strategies: list[HedgeStrategy] = ["delta", "delta_band", "delta_vega", "delta_gamma_vega"]
    summaries = [run_dynamic_hedging(heston_cal.params, st, h_cfg, paths=paths) for st in strategies]
    print("Dynamic Hedging (Short 3M ATM Call under Heston + Transaction Costs):")
    for s in summaries:
        print(
            f"  - {s.strategy:<12s}: Mean={s.mean_pnl:+.3f} | Std={s.std_pnl:.3f} "
            f"({s.hedging_error_pct_of_prem:5.1f}% prem) | CVaR95={s.cvar_95:+.3f} | "
            f"TC=${s.mean_tc_paid:.3f} | Turnover={s.mean_turnover:.2f} sh"
        )

    # 4. Taylor-series Greeks P&L Explain on representative path
    explain = compute_greeks_pnl_explain(
        spot_path=paths.spot[0],
        vol_path=np.sqrt(paths.variance[0]),
        times=paths.times,
        strike=h_cfg.strike,
        tau_total=h_cfg.tau,
        rate=h_cfg.rate,
        option_type="call",
    )
    print(
        f"Greeks P&L Explain (2nd-order Taylor): R^2={explain.r_squared:.5f} | "
        f"RMS Unexplained={explain.rms_unexplained_pct:.2f}%"
    )

    if not args.no_plots:
        fig_dir = Path(args.figures_dir) if args.figures_dir else out_dir
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_sabr_heston_smile(
            spot, rate, float(taus[0]), strikes, market_vols[0],
            sabr_cal.params, heston_cal.params, fig_dir / "sabr_heston_smile.svg",
        )
        plot_hedging_error_dist(summaries, fig_dir / "hedging_error_dist.svg")
        plot_greeks_pnl_explain(explain, fig_dir / "greeks_pnl_explain.svg")
        print(f"Saved 3 SVG figures to {fig_dir}")

    payload = {
        "sabr_rmse_bps": sabr_cal.rmse_vol_bps,
        "heston_rmse_bps": heston_cal.rmse_vol_bps,
        "bs_delta": bs_d,
        "bartlett_delta": bart_d,
        "hedging": [
            {
                "strategy": s.strategy,
                "mean_pnl": s.mean_pnl,
                "std_pnl": s.std_pnl,
                "cvar_95": s.cvar_95,
                "mean_tc_paid": s.mean_tc_paid,
                "hedging_error_pct_of_prem": s.hedging_error_pct_of_prem,
            }
            for s in summaries
        ],
        "greeks_explain_r2": explain.r_squared,
        "greeks_rms_unexplained_pct": explain.rms_unexplained_pct,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def _cmd_real_surface(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = calibrate_real_surface(args.csv, sabr_beta=0.5)
    h = report.heston.params
    d = report.data

    print("=== Real SPY Option Surface Calibration ===")
    print(f"Snapshot: {d.asof} | Spot={d.spot:.2f} | Quotes={len(d.strikes)} across {len(report.sabr_by_expiry)} expiries")
    for exp, res in sorted(report.sabr_by_expiry.items()):
        print(
            f"  SABR {exp}: alpha={res.params.alpha:.3f}, rho={res.params.rho:+.3f}, "
            f"nu={res.params.nu:.3f} | RMSE={res.rmse_vol_bps:.1f} bps"
        )
    print(
        f"Global Heston: kappa={h.kappa:.2f}, theta={h.theta:.4f}, xi={h.xi:.3f}, "
        f"rho={h.rho:+.3f}, v0={h.v0:.4f} | RMSE={report.heston.rmse_vol_bps:.1f} bps | Feller={report.heston.feller_satisfied}"
    )

    surf = compute_dupire_surface(d.spot, d.rate, h, div=d.div)
    print(
        f"Dupire Local Vol Surface: Butterfly violations={surf.butterfly_violations} | "
        f"Calendar violations={surf.calendar_violations}"
    )

    exotics = compare_exotics_heston_vs_bsm(
        spot=d.spot,
        strike=d.spot,
        tau=0.50,
        rate=d.rate,
        params=h,
        div=d.div,
        n_paths=args.paths,
        seed=args.seed,
    )
    print("Exotic Pricing under Calibrated Heston vs ATM-Matched BSM (6M ATM):")
    for ex in exotics:
        print(
            f"  - {ex.product:<28s}: Heston=${ex.heston_price:6.2f} (±{ex.heston_se:.2f}) | "
            f"BSM=${ex.bsm_price:6.2f} (±{ex.bsm_se:.2f}) | Diff={ex.model_diff:+.2f}"
        )

    if not args.no_plots:
        fig_dir = Path(args.figures_dir) if args.figures_dir else out_dir
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_spy_real_surface(report, fig_dir / "spy_real_surface.svg")
        plot_dupire_local_vol(surf, d.spot, fig_dir / "dupire_local_vol.svg")
        print(f"Saved 2 real-surface/Dupire SVG figures to {fig_dir}")

    payload = {
        "asof": d.asof,
        "spot": d.spot,
        "heston_rmse_bps": report.heston.rmse_vol_bps,
        "dupire_butterfly_violations": surf.butterfly_violations,
        "dupire_calendar_violations": surf.calendar_violations,
        "exotics": [
            {
                "product": e.product,
                "heston_price": e.heston_price,
                "bsm_price": e.bsm_price,
                "model_diff": e.model_diff,
            }
            for e in exotics
        ],
    }
    (out_dir / "real_surface_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="volhedge")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Run SABR/Heston calibration, dynamic hedging, and P&L Explain.")
    p_run.add_argument("--paths", type=int, default=1000)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--no-plots", action="store_true")
    p_run.add_argument("--out", type=str, default="results")
    p_run.add_argument("--figures-dir", type=str, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_real = sub.add_parser("real-surface", help="Calibrate SABR/Heston to real SPY option chain, compute Dupire Local Vol & exotics.")
    p_real.add_argument("--csv", type=str, default="data/spy_option_chain.csv")
    p_real.add_argument("--paths", type=int, default=6000)
    p_real.add_argument("--seed", type=int, default=42)
    p_real.add_argument("--no-plots", action="store_true")
    p_real.add_argument("--out", type=str, default="results")
    p_real.add_argument("--figures-dir", type=str, default=None)
    p_real.set_defaults(func=_cmd_real_surface)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
