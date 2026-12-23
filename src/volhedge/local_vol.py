"""Dupire (1994) Local Volatility surface and Breeden-Litzenberger no-arbitrage diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volhedge.bs import implied_vol
from volhedge.heston import HestonParams, heston_price


@dataclass(frozen=True)
class DupireSurface:
    """Dupire local volatility surface and arbitrage-free diagnostics."""

    strikes: np.ndarray  # shape (nK,)
    taus: np.ndarray  # shape (nT,)
    implied_vol: np.ndarray  # shape (nT, nK)
    local_vol: np.ndarray  # shape (nT, nK)
    rnd_density: np.ndarray  # Breeden-Litzenberger risk-neutral density (nT, nK)
    butterfly_violations: int
    calendar_violations: int


def compute_dupire_surface(
    spot: float,
    rate: float,
    params: HestonParams,
    strikes: np.ndarray | None = None,
    taus: np.ndarray | None = None,
    div: float = 0.0,
) -> DupireSurface:
    """Extract Dupire local volatility sigma_loc(K, T) from an arbitrage-free Heston surface.

    Uses Dupire's PDE formula:
        sigma_loc^2(K, T) = (dC/dT + (r - q) K dC/dK + q C) / (0.5 * K^2 * d^2C/dK^2)
    with central finite differences on exact Fourier Heston call prices.
    """
    if strikes is None:
        strikes = np.linspace(0.85 * spot, 1.15 * spot, 19)
    else:
        strikes = np.asarray(strikes, dtype=float)
    if taus is None:
        taus = np.array([0.15, 0.25, 0.40, 0.60, 0.85, 1.10], dtype=float)
    else:
        taus = np.asarray(taus, dtype=float)

    nT, nK = len(taus), len(strikes)
    iv_grid = np.zeros((nT, nK), dtype=float)
    lv_grid = np.zeros((nT, nK), dtype=float)
    rnd_grid = np.zeros((nT, nK), dtype=float)
    butterfly_violations = 0
    calendar_violations = 0

    for i, T in enumerate(taus):
        dT = max(2e-3, 0.01 * T)
        for j, K in enumerate(strikes):
            dK = max(0.25, 0.005 * K)
            c0 = heston_price(spot, K, T, rate, params, "call", div=div)
            c_up_k = heston_price(spot, K + dK, T, rate, params, "call", div=div)
            c_dn_k = heston_price(spot, K - dK, T, rate, params, "call", div=div)
            c_up_t = heston_price(spot, K, T + dT, rate, params, "call", div=div)
            c_dn_t = heston_price(spot, K, T - dT, rate, params, "call", div=div)

            dc_dt = (c_up_t - c_dn_t) / (2.0 * dT)
            dc_dk = (c_up_k - c_dn_k) / (2.0 * dK)
            d2c_dk2 = (c_up_k - 2.0 * c0 + c_dn_k) / (dK * dK)

            num = dc_dt + (rate - div) * K * dc_dk + div * c0
            den = 0.5 * (K**2) * d2c_dk2

            if d2c_dk2 < -1e-10:
                butterfly_violations += 1
            if num < -1e-10:
                calendar_violations += 1

            rnd_grid[i, j] = np.exp(rate * T) * max(d2c_dk2, 0.0)
            if num > 1e-12 and den > 1e-12:
                lv_grid[i, j] = float(np.sqrt(num / den))
            else:
                lv_grid[i, j] = np.nan

            try:
                iv_grid[i, j] = implied_vol(c0, spot, K, T, rate, "call", div=div)
            except ValueError:
                iv_grid[i, j] = np.nan

    return DupireSurface(
        strikes=strikes,
        taus=taus,
        implied_vol=iv_grid,
        local_vol=lv_grid,
        rnd_density=rnd_grid,
        butterfly_violations=butterfly_violations,
        calendar_violations=calendar_violations,
    )
