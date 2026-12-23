"""Publication-grade SVG plots for SABR/Heston calibration, dynamic hedging, and Greeks P&L Explain."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from volhedge.bs import implied_vol
from volhedge.hedging import GreeksPnLExplain, HedgingSummary
from volhedge.heston import HestonParams, heston_price
from volhedge.local_vol import DupireSurface
from volhedge.market_data import RealSurfaceCalibrationReport
from volhedge.sabr import SABRParams, sabr_implied_vol


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def plot_sabr_heston_smile(
    spot: float,
    rate: float,
    tau: float,
    strikes: np.ndarray,
    market_vols: np.ndarray,
    sabr_params: SABRParams,
    heston_params: HestonParams,
    out_path: Path,
) -> None:
    _style()
    fwd = spot * np.exp(rate * tau)
    sabr_fit = np.array([sabr_implied_vol(fwd, float(k), tau, sabr_params) for k in strikes])
    heston_fit = np.array(
        [
            implied_vol(
                heston_price(spot, float(k), tau, rate, heston_params, "call"),
                spot,
                float(k),
                tau,
                rate,
                "call",
            )
            for k in strikes
        ]
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.scatter(strikes, market_vols * 100.0, color="#0F172A", s=45, zorder=5, label="Target Smile")
    ax.plot(strikes, sabr_fit * 100.0, color="#0D9488", lw=2.3, label=f"SABR ($\\rho={sabr_params.rho:.2f}, \\nu={sabr_params.nu:.2f}$)")
    ax.plot(strikes, heston_fit * 100.0, color="#DC2626", lw=2.0, ls="--", label=f"Heston ($\\rho={heston_params.rho:.2f}, \\xi={heston_params.xi:.2f}$)")
    ax.set_title(f"Implied Volatility Smile Calibration ($T={tau:.2f}$y, $S_0={spot:.0f}$)")
    ax.set_xlabel("Strike $K$")
    ax.set_ylabel("Implied Volatility (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_hedging_error_dist(summaries: list[HedgingSummary], out_path: Path) -> None:
    _style()
    colors = ["#64748B", "#0D9488", "#1E3A5F", "#D97706"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for s, c in zip(summaries, colors, strict=False):
        ax1.hist(
            s.terminal_pnl,
            bins=35,
            density=True,
            alpha=0.35,
            color=c,
            edgecolor=c,
            lw=1.1,
            label=f"{s.strategy} (Std={s.std_pnl:.2f})",
        )
    ax1.axvline(0.0, color="#0F172A", lw=1.0, ls="--")
    ax1.set_title("Terminal Hedging P&L Distribution (Heston + TC)")
    ax1.set_xlabel("Terminal Hedging P&L ($)")
    ax1.set_ylabel("Density")
    ax1.legend(fontsize=8.5)

    names = [s.strategy for s in summaries]
    errs = [s.hedging_error_pct_of_prem for s in summaries]
    tcs = [s.mean_tc_paid / max(s.initial_option_price, 1e-8) * 100.0 for s in summaries]
    x = np.arange(len(names))
    w = 0.36
    ax2.bar(x - w / 2, errs, width=w, color="#1E3A5F", label="Hedging Error Std (% of Prem)")
    ax2.bar(x + w / 2, tcs, width=w, color="#DC2626", label="Mean TC Paid (% of Prem)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_title("Hedging Risk vs Transaction Cost Trade-off")
    ax2.set_ylabel("% of Initial Option Premium")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_greeks_pnl_explain(explain: GreeksPnLExplain, out_path: Path) -> None:
    _style()
    days = np.arange(1, len(explain.actual_dv) + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 6.0), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]})

    ax1.plot(days, np.cumsum(explain.actual_dv), color="#0F172A", lw=2.3, label="Actual Cumulative $\\Delta V$")
    ax1.plot(days, np.cumsum(explain.explained_dv), color="#0D9488", lw=1.9, ls="--", label=f"2nd-Order Greeks Explain ($R^2={explain.r_squared:.4f}$)")
    ax1.plot(days, np.cumsum(explain.delta_pnl), color="#3B82F6", lw=1.2, alpha=0.8, label="Delta")
    ax1.plot(days, np.cumsum(explain.gamma_pnl + explain.theta_pnl), color="#D97706", lw=1.2, alpha=0.85, label="Gamma + Theta")
    ax1.plot(days, np.cumsum(explain.vega_pnl + explain.vanna_pnl + explain.volga_pnl), color="#8B5CF6", lw=1.2, alpha=0.85, label="Vega + Vanna + Volga")
    ax1.set_title("Taylor-Series Greeks P&L Explain on Stochastic Volatility Path")
    ax1.set_ylabel("Cumulative Option P&L ($)")
    ax1.legend(ncol=3, fontsize=8.5)

    ax2.bar(days, explain.unexplained_dv, color="#DC2626", alpha=0.75, label=f"Daily Unexplained Residual (RMS={explain.rms_unexplained_pct:.2f}%)")
    ax2.axhline(0.0, color="#64748B", lw=0.8)
    ax2.set_xlabel("Trading Day")
    ax2.set_ylabel("Residual ($)")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_spy_real_surface(report: RealSurfaceCalibrationReport, out_path: Path) -> None:
    _style()
    data = report.data
    exps = sorted(report.sabr_by_expiry.keys())
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharey=False)
    axes_flat = axes.ravel()

    for ax, exp in zip(axes_flat, exps, strict=False):
        mask = np.array([e == exp for e in data.expiries], dtype=bool)
        ks = data.strikes[mask]
        ivs = data.market_ivs[mask]
        tau = float(data.taus[mask][0])
        fwd = data.spot * np.exp((data.rate - data.div) * tau)
        sabr_res = report.sabr_by_expiry[exp]

        sabr_ivs = np.array([sabr_implied_vol(fwd, float(k), tau, sabr_res.params) for k in ks])
        heston_ivs = np.array(
            [
                implied_vol(
                    heston_price(data.spot, float(k), tau, data.rate, report.heston.params, "call", data.div),
                    data.spot,
                    float(k),
                    tau,
                    data.rate,
                    "call",
                    data.div,
                )
                for k in ks
            ]
        )

        ax.scatter(ks / data.spot * 100.0, ivs * 100.0, color="#0F172A", s=34, zorder=5, label="SPY Market IV")
        ax.plot(ks / data.spot * 100.0, sabr_ivs * 100.0, color="#0D9488", lw=2.0, label=f"SABR ({sabr_res.rmse_vol_bps:.0f}bp)")
        ax.plot(ks / data.spot * 100.0, heston_ivs * 100.0, color="#DC2626", lw=1.8, ls="--", label="Heston Global")
        ax.set_title(f"SPY {exp} (T={tau * 365:.0f}d, S={data.spot:.1f})")
        ax.set_xlabel("Moneyness K/S (%)")
        ax.set_ylabel("Implied Vol (%)")
        ax.legend(fontsize=8)

    fig.suptitle(
        f"Real SPY Option Chain Calibration (Global Heston RMSE = {report.heston.rmse_vol_bps:.1f} bps)",
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_dupire_local_vol(surf: DupireSurface, spot: float, out_path: Path) -> None:
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    m_pct = surf.strikes / spot * 100.0
    colors = ["#0F172A", "#1E3A5F", "#0D9488", "#D97706", "#DC2626", "#7C3AED"]

    for i in [0, 2, len(surf.taus) - 1]:
        t = surf.taus[i]
        c = colors[i % len(colors)]
        ax1.plot(m_pct, surf.implied_vol[i] * 100.0, color=c, lw=1.6, ls="--", label=f"IV T={t:.2f}y")
        ax1.plot(m_pct, surf.local_vol[i] * 100.0, color=c, lw=2.2, label=f"Local Vol T={t:.2f}y")
    ax1.set_title("Dupire Local Volatility vs Implied Volatility")
    ax1.set_xlabel("Moneyness K/S (%)")
    ax1.set_ylabel("Volatility (%)")
    ax1.legend(ncol=2, fontsize=8)

    for i in [0, 2, len(surf.taus) - 1]:
        t = surf.taus[i]
        c = colors[i % len(colors)]
        ax2.plot(m_pct, surf.rnd_density[i], color=c, lw=2.0, label=f"RND T={t:.2f}y")
    ax2.set_title(
        f"Breeden-Litzenberger RND (Butterfly/Cal Violations: {surf.butterfly_violations}/{surf.calendar_violations})"
    )
    ax2.set_xlabel("Moneyness K/S (%)")
    ax2.set_ylabel("Risk-Neutral Density q(K, T)")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)
