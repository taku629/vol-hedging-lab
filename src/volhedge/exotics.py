"""Path-dependent exotic options (Barrier & Asian) under Heston vs flat-vol BSM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volhedge.bs import bs_price, implied_vol
from volhedge.heston import HestonParams, heston_price, simulate_heston_paths


@dataclass(frozen=True)
class ExoticComparison:
    """Price comparison between Heston Stochastic Vol and ATM-matched flat-vol BSM."""

    product: str
    heston_price: float
    heston_se: float
    bsm_price: float
    bsm_se: float
    model_diff: float  # Heston - BSM (vol smile / vol-of-vol impact)
    atm_iv: float


def _simulate_gbm_paths(
    spot0: float,
    tau: float,
    rate: float,
    vol: float,
    n_paths: int,
    n_steps: int,
    seed: int,
    div: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    half = n_paths // 2
    z_half = rng.standard_normal((half, n_steps))
    z = np.vstack([z_half, -z_half])
    if z.shape[0] < n_paths:
        z = np.vstack([z, rng.standard_normal((1, n_steps))])
    drift = (rate - div - 0.5 * vol * vol) * dt
    diff = vol * np.sqrt(dt) * z
    log_s = np.zeros((n_paths, n_steps + 1), dtype=float)
    log_s[:, 0] = np.log(spot0)
    log_s[:, 1:] = np.log(spot0) + np.cumsum(drift + diff, axis=1)
    return np.exp(log_s)


def _mc_with_vanilla_cv(
    payoffs: np.ndarray,
    vanilla_payoffs: np.ndarray,
    exact_vanilla_price: float,
    disc: float,
) -> tuple[float, float]:
    """Discounted Monte Carlo price & standard error with European call control variate."""
    y = disc * payoffs
    x = disc * vanilla_payoffs
    var_x = float(np.var(x, ddof=1))
    beta = float(np.cov(y, x, ddof=1)[0, 1] / var_x) if var_x > 1e-12 else 0.0
    adj = y - beta * (x - exact_vanilla_price)
    mean = float(np.mean(adj))
    se = float(np.std(adj, ddof=1) / np.sqrt(len(adj)))
    return mean, se


def compare_exotics_heston_vs_bsm(
    spot: float,
    strike: float,
    tau: float,
    rate: float,
    params: HestonParams,
    div: float = 0.0,
    n_paths: int = 8000,
    n_steps: int = 126,
    seed: int = 42,
) -> list[ExoticComparison]:
    """Price Down-and-Out Call, Up-and-Out Call, and Arithmetic Asian Call under Heston vs BSM.

    Both models are calibrated to the EXACT same ATM vanilla call price so that any
    price difference isolates skew & stochastic volatility (vol-of-vol) impact.
    """
    exact_heston_van = heston_price(spot, strike, tau, rate, params, "call", div=div)
    atm_iv = implied_vol(exact_heston_van, spot, strike, tau, rate, "call", div=div)
    exact_bsm_van = bs_price(spot, strike, tau, rate, atm_iv, "call", div=div)

    h_paths = simulate_heston_paths(
        spot0=spot,
        tau=tau,
        rate=rate,
        params=params,
        n_paths=n_paths,
        n_steps=n_steps,
        seed=seed,
        div=div,
    ).spot
    b_paths = _simulate_gbm_paths(
        spot0=spot,
        tau=tau,
        rate=rate,
        vol=atm_iv,
        n_paths=n_paths,
        n_steps=n_steps,
        seed=seed,
        div=div,
    )

    disc = float(np.exp(-rate * tau))
    h_van = np.maximum(h_paths[:, -1] - strike, 0.0)
    b_van = np.maximum(b_paths[:, -1] - strike, 0.0)

    results: list[ExoticComparison] = []

    # 1. Down-and-Out Call (barrier at 85% of spot)
    barrier_dn = 0.85 * spot
    h_do = h_van * (np.min(h_paths, axis=1) > barrier_dn)
    b_do = b_van * (np.min(b_paths, axis=1) > barrier_dn)
    hp, hse = _mc_with_vanilla_cv(h_do, h_van, exact_heston_van, disc)
    bp, bse = _mc_with_vanilla_cv(b_do, b_van, exact_bsm_van, disc)
    results.append(
        ExoticComparison(
            product="Down-and-Out Call (B=85%)",
            heston_price=hp,
            heston_se=hse,
            bsm_price=bp,
            bsm_se=bse,
            model_diff=hp - bp,
            atm_iv=atm_iv,
        )
    )

    # 2. Up-and-Out Call (barrier at 120% of spot)
    barrier_up = 1.20 * spot
    h_uo = h_van * (np.max(h_paths, axis=1) < barrier_up)
    b_uo = b_van * (np.max(b_paths, axis=1) < barrier_up)
    hp, hse = _mc_with_vanilla_cv(h_uo, h_van, exact_heston_van, disc)
    bp, bse = _mc_with_vanilla_cv(b_uo, b_van, exact_bsm_van, disc)
    results.append(
        ExoticComparison(
            product="Up-and-Out Call (B=120%)",
            heston_price=hp,
            heston_se=hse,
            bsm_price=bp,
            bsm_se=bse,
            model_diff=hp - bp,
            atm_iv=atm_iv,
        )
    )

    # 3. Arithmetic Asian Call
    h_asian = np.maximum(np.mean(h_paths[:, 1:], axis=1) - strike, 0.0)
    b_asian = np.maximum(np.mean(b_paths[:, 1:], axis=1) - strike, 0.0)
    hp, hse = _mc_with_vanilla_cv(h_asian, h_van, exact_heston_van, disc)
    bp, bse = _mc_with_vanilla_cv(b_asian, b_van, exact_bsm_van, disc)
    results.append(
        ExoticComparison(
            product="Arithmetic Asian Call",
            heston_price=hp,
            heston_se=hse,
            bsm_price=bp,
            bsm_se=bse,
            model_diff=hp - bp,
            atm_iv=atm_iv,
        )
    )

    return results
