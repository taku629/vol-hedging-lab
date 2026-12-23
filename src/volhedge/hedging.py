"""Discrete-time dynamic Delta/Gamma/Vega hedging simulator and Taylor-series Greeks P&L Explain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from volhedge.bs import OptionType, bs_greeks, bs_price
from volhedge.heston import HestonParams, HestonPaths, simulate_heston_paths

HedgeStrategy = Literal["delta", "delta_band", "delta_vega", "delta_gamma_vega"]


@dataclass(frozen=True)
class HedgingConfig:
    """Configuration for dynamic hedging of a short European option under Heston dynamics."""

    spot0: float = 100.0
    strike: float = 100.0
    tau: float = 0.25  # 3-month option (~63 trading days)
    rate: float = 0.04
    option_type: OptionType = "call"
    n_steps: int = 63
    n_paths: int = 1000
    stock_tc_bps: float = 2.0  # proportional half-spread on underlying shares
    option_tc_bps: float = 25.0  # proportional half-spread on hedging option
    band_half_width: float = 0.05  # Whalley-Wilmott no-trade Delta band
    seed: int = 42


@dataclass(frozen=True)
class HedgingSummary:
    """Hedging error distribution summary across simulated Heston paths."""

    strategy: HedgeStrategy
    mean_pnl: float
    std_pnl: float
    cvar_95: float
    mean_tc_paid: float
    mean_turnover: float
    initial_option_price: float
    hedging_error_pct_of_prem: float  # std_pnl / initial_option_price
    terminal_pnl: np.ndarray


@dataclass(frozen=True)
class GreeksPnLExplain:
    """Daily Taylor-series Greeks P&L attribution for a single option path."""

    times: np.ndarray
    actual_dv: np.ndarray
    delta_pnl: np.ndarray
    gamma_pnl: np.ndarray
    theta_pnl: np.ndarray
    vega_pnl: np.ndarray
    vanna_pnl: np.ndarray
    volga_pnl: np.ndarray
    explained_dv: np.ndarray
    unexplained_dv: np.ndarray
    r_squared: float
    rms_unexplained_pct: float


def run_dynamic_hedging(
    heston_params: HestonParams,
    strategy: HedgeStrategy = "delta",
    config: HedgingConfig | None = None,
    paths: HestonPaths | None = None,
) -> HedgingSummary:
    """Simulate dynamically hedging a SHORT European option under Heston stochastic vol & TC."""
    cfg = config or HedgingConfig()
    sim = paths or simulate_heston_paths(
        spot0=cfg.spot0,
        tau=cfg.tau,
        rate=cfg.rate,
        params=heston_params,
        n_paths=cfg.n_paths,
        n_steps=cfg.n_steps,
        seed=cfg.seed,
    )

    n_paths = sim.spot.shape[0]
    n_steps = sim.spot.shape[1] - 1
    dt = cfg.tau / n_steps
    stock_tc = cfg.stock_tc_bps * 1e-4
    opt_tc = cfg.option_tc_bps * 1e-4

    # Secondary hedging options:
    # - Option 1: same maturity (or +0.08y) slightly OTM call (high Gamma/Vega ratio)
    # - Option 2: +0.50y ATM call (high Vega/Gamma ratio)
    h1_tau_extra = 0.08
    h1_strike = cfg.strike * 1.03
    h2_tau_extra = 0.50
    h2_strike = cfg.strike

    vol0 = float(np.sqrt(heston_params.v0))
    init_prem = bs_price(cfg.spot0, cfg.strike, cfg.tau, cfg.rate, vol0, cfg.option_type)

    terminal_pnl = np.empty(n_paths, dtype=float)
    tc_paid_arr = np.empty(n_paths, dtype=float)
    turnover_arr = np.empty(n_paths, dtype=float)

    for p in range(n_paths):
        s_path = sim.spot[p]
        v_path = sim.variance[p]

        cash = init_prem  # short 1 target option -> receive premium at t=0
        shares = 0.0
        q1 = 0.0
        q2 = 0.0
        tc_total = 0.0
        turnover = 0.0

        for step in range(n_steps):
            t_rem = cfg.tau - step * dt
            s_t = float(s_path[step])
            sig_t = float(np.sqrt(max(v_path[step], 1e-8)))

            g_tgt = bs_greeks(s_t, cfg.strike, t_rem, cfg.rate, sig_t, cfg.option_type)

            if strategy == "delta_vega":
                g2 = bs_greeks(s_t, h2_strike, t_rem + h2_tau_extra, cfg.rate, sig_t, "call")
                target_q2 = float(np.clip(g_tgt.vega / max(g2.vega, 1e-8), -2.0, 2.0))
                dq2 = target_q2 - q2
                cost2 = abs(dq2) * g2.price * opt_tc
                cash -= dq2 * g2.price + cost2
                tc_total += cost2
                q2 = target_q2
                net_delta_needed = g_tgt.delta - q2 * g2.delta
            elif strategy == "delta_gamma_vega":
                g1 = bs_greeks(s_t, h1_strike, t_rem + h1_tau_extra, cfg.rate, sig_t, "call")
                g2 = bs_greeks(s_t, h2_strike, t_rem + h2_tau_extra, cfg.rate, sig_t, "call")
                mat = np.array([[g1.gamma, g2.gamma], [g1.vega, g2.vega]], dtype=float)
                rhs = np.array([g_tgt.gamma, g_tgt.vega], dtype=float)
                det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
                if abs(det) > 1e-8 and t_rem > 0.02:
                    sol = np.linalg.solve(mat, rhs)
                    target_q1 = float(np.clip(sol[0], -2.5, 2.5))
                    target_q2 = float(np.clip(sol[1], -2.5, 2.5))
                else:
                    target_q1 = 0.0
                    target_q2 = float(np.clip(g_tgt.vega / max(g2.vega, 1e-8), -2.0, 2.0))
                dq1 = target_q1 - q1
                dq2 = target_q2 - q2
                cost_opt = (abs(dq1) * g1.price + abs(dq2) * g2.price) * opt_tc
                cash -= dq1 * g1.price + dq2 * g2.price + cost_opt
                tc_total += cost_opt
                q1, q2 = target_q1, target_q2
                net_delta_needed = g_tgt.delta - q1 * g1.delta - q2 * g2.delta
            else:
                net_delta_needed = g_tgt.delta

            # Rebalance underlying shares (with optional Whalley-Wilmott no-trade band)
            if strategy == "delta_band" and step > 0:
                diff = net_delta_needed - shares
                if abs(diff) <= cfg.band_half_width:
                    target_shares = shares
                else:
                    target_shares = net_delta_needed - np.sign(diff) * cfg.band_half_width
            else:
                target_shares = net_delta_needed

            dq_s = target_shares - shares
            cost_s = abs(dq_s) * s_t * stock_tc
            cash -= dq_s * s_t + cost_s
            tc_total += cost_s
            turnover += abs(dq_s)
            shares = target_shares

            # Accrue risk-free interest on cash account over dt
            cash *= float(np.exp(cfg.rate * dt))

        # Terminal settlement at t = T
        s_T = float(s_path[-1])
        sig_T = float(np.sqrt(max(v_path[-1], 1e-8)))
        payoff = max(s_T - cfg.strike, 0.0) if cfg.option_type == "call" else max(cfg.strike - s_T, 0.0)

        h_opt_val = 0.0
        if abs(q1) > 1e-12:
            h_opt_val += q1 * bs_price(s_T, h1_strike, h1_tau_extra, cfg.rate, sig_T, "call")
        if abs(q2) > 1e-12:
            h_opt_val += q2 * bs_price(s_T, h2_strike, h2_tau_extra, cfg.rate, sig_T, "call")

        terminal_pnl[p] = cash + shares * s_T + h_opt_val - payoff
        tc_paid_arr[p] = tc_total
        turnover_arr[p] = turnover

    q05 = float(np.percentile(terminal_pnl, 5.0))
    tail = terminal_pnl[terminal_pnl <= q05]
    cvar_95 = float(np.mean(tail)) if len(tail) else q05
    std_pnl = float(np.std(terminal_pnl, ddof=1))

    return HedgingSummary(
        strategy=strategy,
        mean_pnl=float(np.mean(terminal_pnl)),
        std_pnl=std_pnl,
        cvar_95=cvar_95,
        mean_tc_paid=float(np.mean(tc_paid_arr)),
        mean_turnover=float(np.mean(turnover_arr)),
        initial_option_price=init_prem,
        hedging_error_pct_of_prem=float(std_pnl / max(init_prem, 1e-8) * 100.0),
        terminal_pnl=terminal_pnl,
    )


def compute_greeks_pnl_explain(
    spot_path: np.ndarray,
    vol_path: np.ndarray,
    times: np.ndarray,
    strike: float,
    tau_total: float,
    rate: float,
    option_type: OptionType = "call",
) -> GreeksPnLExplain:
    """Decompose daily option mark-to-market change dV into 1st & 2nd order Taylor Greeks."""
    n_steps = len(times) - 1
    actual_dv = np.empty(n_steps, dtype=float)
    delta_pnl = np.empty(n_steps, dtype=float)
    gamma_pnl = np.empty(n_steps, dtype=float)
    theta_pnl = np.empty(n_steps, dtype=float)
    vega_pnl = np.empty(n_steps, dtype=float)
    vanna_pnl = np.empty(n_steps, dtype=float)
    volga_pnl = np.empty(n_steps, dtype=float)

    for i in range(n_steps):
        t_rem0 = max(tau_total - float(times[i]), 1e-6)
        t_rem1 = max(tau_total - float(times[i + 1]), 1e-10)
        dt = float(times[i + 1] - times[i])
        ds = float(spot_path[i + 1] - spot_path[i])
        dsig = float(vol_path[i + 1] - vol_path[i])

        g0 = bs_greeks(float(spot_path[i]), strike, t_rem0, rate, float(vol_path[i]), option_type)
        v1 = bs_price(float(spot_path[i + 1]), strike, t_rem1, rate, float(vol_path[i + 1]), option_type)

        actual_dv[i] = v1 - g0.price
        delta_pnl[i] = g0.delta * ds
        gamma_pnl[i] = 0.5 * g0.gamma * (ds**2)
        theta_pnl[i] = g0.theta * dt
        vega_pnl[i] = g0.vega * dsig
        vanna_pnl[i] = g0.vanna * ds * dsig
        volga_pnl[i] = 0.5 * g0.volga * (dsig**2)

    explained = delta_pnl + gamma_pnl + theta_pnl + vega_pnl + vanna_pnl + volga_pnl
    unexplained = actual_dv - explained

    ss_res = float(np.sum(unexplained**2))
    ss_tot = float(np.sum((actual_dv - np.mean(actual_dv)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-18)
    rms_unexp = float(np.sqrt(np.mean(unexplained**2)) / max(np.sqrt(np.mean(actual_dv**2)), 1e-12) * 100.0)

    return GreeksPnLExplain(
        times=times[1:],
        actual_dv=actual_dv,
        delta_pnl=delta_pnl,
        gamma_pnl=gamma_pnl,
        theta_pnl=theta_pnl,
        vega_pnl=vega_pnl,
        vanna_pnl=vanna_pnl,
        volga_pnl=volga_pnl,
        explained_dv=explained,
        unexplained_dv=unexplained,
        r_squared=r2,
        rms_unexplained_pct=rms_unexp,
    )
