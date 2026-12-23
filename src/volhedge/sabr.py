"""Hagan et al. (2002) SABR stochastic volatility model, smile calibration, and Bartlett Delta."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from volhedge.bs import OptionType, bs_greeks


@dataclass(frozen=True)
class SABRParams:
    """SABR model parameters: dF = alpha F^beta dW1, dalpha = nu alpha dW2, d<W1,W2> = rho dt."""

    alpha: float
    beta: float
    rho: float
    nu: float


@dataclass(frozen=True)
class SABRCalibrationResult:
    """Calibrated SABR parameters and smile fit diagnostics."""

    params: SABRParams
    rmse_vol_bps: float
    max_abs_err_bps: float
    fitted_vols: np.ndarray


def sabr_implied_vol(
    forward: float,
    strike: float,
    tau: float,
    params: SABRParams,
) -> float:
    """Hagan et al. (2002) lognormal implied volatility expansion."""
    f = float(forward)
    k = float(strike)
    t = float(tau)
    a, b, rho, nu = params.alpha, params.beta, params.rho, params.nu
    one_m_b = 1.0 - b

    if abs(f - k) / max(f, 1e-12) < 1e-7:
        # Exact ATM limit
        f_pow = f**one_m_b
        term1 = ((one_m_b**2) / 24.0) * (a**2) / (f_pow**2)
        term2 = 0.25 * (rho * b * nu * a) / f_pow
        term3 = ((2.0 - 3.0 * rho**2) / 24.0) * (nu**2)
        return float((a / f_pow) * (1.0 + (term1 + term2 + term3) * t))

    log_fk = np.log(f / k)
    fk_mid = (f * k) ** (0.5 * one_m_b)
    z = (nu / max(a, 1e-12)) * fk_mid * log_fk
    disc = np.sqrt(max(1.0 - 2.0 * rho * z + z * z, 1e-16))
    x_z = np.log((disc + z - rho) / max(1.0 - rho, 1e-12))
    z_over_xz = 1.0 if abs(z) < 1e-7 else z / x_z

    denom = fk_mid * (
        1.0
        + ((one_m_b**2) / 24.0) * (log_fk**2)
        + ((one_m_b**4) / 1920.0) * (log_fk**4)
    )
    corr = 1.0 + (
        ((one_m_b**2) / 24.0) * (a**2) / (fk_mid**2)
        + 0.25 * (rho * b * nu * a) / fk_mid
        + ((2.0 - 3.0 * rho**2) / 24.0) * (nu**2)
    ) * t
    return float((a / denom) * z_over_xz * corr)


def calibrate_sabr(
    forward: float,
    strikes: np.ndarray,
    market_vols: np.ndarray,
    tau: float,
    beta: float = 0.5,
) -> SABRCalibrationResult:
    """Calibrate SABR (alpha, rho, nu) for fixed beta to a single-expiry implied vol smile."""
    k_arr = np.asarray(strikes, dtype=float)
    v_arr = np.asarray(market_vols, dtype=float)

    atm_vol = float(np.interp(forward, k_arr, v_arr))
    alpha0 = max(atm_vol * (forward ** (1.0 - beta)), 1e-3)
    x0 = np.array([alpha0, -0.35, 0.45], dtype=float)
    lower = np.array([1e-4, -0.995, 1e-4], dtype=float)
    upper = np.array([5.0 * max(forward ** (1.0 - beta), 1.0), 0.995, 4.0], dtype=float)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = SABRParams(alpha=float(x[0]), beta=beta, rho=float(x[1]), nu=float(x[2]))
        model = np.array([sabr_implied_vol(forward, float(k), tau, p) for k in k_arr])
        return model - v_arr

    sol = least_squares(residuals, x0=x0, bounds=(lower, upper), method="trf", ftol=1e-12, xtol=1e-12)
    p_opt = SABRParams(alpha=float(sol.x[0]), beta=beta, rho=float(sol.x[1]), nu=float(sol.x[2]))
    fitted = np.array([sabr_implied_vol(forward, float(k), tau, p_opt) for k in k_arr])
    err_bps = (fitted - v_arr) * 1e4
    return SABRCalibrationResult(
        params=p_opt,
        rmse_vol_bps=float(np.sqrt(np.mean(err_bps**2))),
        max_abs_err_bps=float(np.max(np.abs(err_bps))),
        fitted_vols=fitted,
    )


def sabr_bartlett_delta(
    spot: float,
    strike: float,
    tau: float,
    rate: float,
    params: SABRParams,
    option_type: OptionType = "call",
    div: float = 0.0,
    bump: float = 1e-3,
) -> tuple[float, float]:
    """Compute (BS Delta, SABR-adjusted Bartlett Delta) accounting for smile backbone shift."""
    fwd = spot * np.exp((rate - div) * tau)
    vol = sabr_implied_vol(fwd, strike, tau, params)
    g = bs_greeks(spot, strike, tau, rate, vol, option_type, div)

    # Central finite difference d(sigma_SABR)/dS including Bartlett's d(alpha)/dF = rho * nu / F^beta
    ds = spot * bump
    f_up = (spot + ds) * np.exp((rate - div) * tau)
    f_dn = (spot - ds) * np.exp((rate - div) * tau)
    d_alpha = params.rho * params.nu / (fwd**params.beta) * (f_up - fwd)

    p_up = SABRParams(max(params.alpha + d_alpha, 1e-5), params.beta, params.rho, params.nu)
    p_dn = SABRParams(max(params.alpha - d_alpha, 1e-5), params.beta, params.rho, params.nu)
    v_up = sabr_implied_vol(f_up, strike, tau, p_up)
    v_dn = sabr_implied_vol(f_dn, strike, tau, p_dn)
    dsig_ds = (v_up - v_dn) / (2.0 * ds)

    bartlett_delta = float(g.delta + g.vega * dsig_ds)
    return g.delta, bartlett_delta
