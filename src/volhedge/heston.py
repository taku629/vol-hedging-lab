"""Heston (1993) stochastic volatility Fourier pricer, calibration, and correlated path simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from volhedge.bs import OptionType, implied_vol

# Precompute 64-point Gauss-Legendre nodes on [0, u_max] for fast, accurate Fourier integration
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


@dataclass(frozen=True)
class HestonParams:
    """Heston stochastic volatility parameters."""

    kappa: float  # mean reversion speed of variance
    theta: float  # long-run variance
    xi: float  # vol-of-vol
    rho: float  # spot-variance correlation
    v0: float  # initial instantaneous variance

    @property
    def feller_ratio(self) -> float:
        """2 * kappa * theta / xi^2; strictly > 1 satisfies the Feller positivity condition."""
        return float((2.0 * self.kappa * self.theta) / max(self.xi**2, 1e-12))

    @property
    def satisfies_feller(self) -> bool:
        return self.feller_ratio > 1.0


@dataclass(frozen=True)
class HestonCalibrationResult:
    """Calibrated Heston parameters and multi-expiry surface fit diagnostics."""

    params: HestonParams
    rmse_vol_bps: float
    max_abs_err_bps: float
    feller_satisfied: bool


@dataclass(frozen=True)
class HestonPaths:
    """Simulated correlated (spot, variance) paths under Heston dynamics."""

    times: np.ndarray  # (M+1,)
    spot: np.ndarray  # (n_paths, M+1)
    variance: np.ndarray  # (n_paths, M+1)


def _heston_char_func(
    u: np.ndarray,
    tau: float,
    rate: float,
    div: float,
    params: HestonParams,
) -> np.ndarray:
    """Little Heston Trap (Albrecher et al. 2007) characteristic function of log(S_T / S_0)."""
    iu = 1j * u
    kappa, theta, xi, rho, v0 = params.kappa, params.theta, params.xi, params.rho, params.v0
    a = kappa * theta
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + (xi * xi) * (u * u + iu))
    g = (b - d) / (b + d)
    exp_dt = np.exp(-d * tau)
    c_term = (rate - div) * iu * tau + (a / (xi * xi)) * (
        (b - d) * tau - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))
    )
    d_term = ((b - d) / (xi * xi)) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
    return np.exp(c_term + d_term * v0)


def heston_price(
    spot: float,
    strike: float,
    tau: float,
    rate: float,
    params: HestonParams,
    option_type: OptionType = "call",
    div: float = 0.0,
    u_max: float = 120.0,
) -> float:
    """Exact European option price under Heston (1993) via Gauss-Legendre Fourier inversion."""
    if tau <= 1e-10:
        return float(max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0))

    # Map [-1, 1] -> [1e-6, u_max]
    u = 0.5 * (u_max - 1e-6) * _GL_X + 0.5 * (u_max + 1e-6)
    w = 0.5 * (u_max - 1e-6) * _GL_W
    log_m = np.log(strike / spot)

    # P2 = 0.5 + (1/pi) * int_0^inf Re[exp(-i u log(K/S)) phi(u) / (i u)] du
    phi_u = _heston_char_func(u, tau, rate, div, params)
    # P1 uses phi(u - i) / phi(-i)
    phi_u_mi = _heston_char_func(u - 1j, tau, rate, div, params)
    phi_mi = np.exp((rate - div) * tau)  # exact E[S_T / S_0]

    exp_factor = np.exp(-1j * u * log_m)
    integrand_p1 = np.real(exp_factor * (phi_u_mi / phi_mi) / (1j * u))
    integrand_p2 = np.real(exp_factor * phi_u / (1j * u))

    p1 = 0.5 + (1.0 / np.pi) * float(np.dot(w, integrand_p1))
    p2 = 0.5 + (1.0 / np.pi) * float(np.dot(w, integrand_p2))

    df_r = np.exp(-rate * tau)
    df_q = np.exp(-div * tau)
    call = max(spot * df_q * p1 - strike * df_r * p2, max(spot * df_q - strike * df_r, 0.0))
    if option_type == "call":
        return float(call)
    # Exact put-call parity
    put = call - spot * df_q + strike * df_r
    return float(max(put, 0.0))


def calibrate_heston(
    spot: float,
    rate: float,
    strikes: np.ndarray,
    taus: np.ndarray,
    market_vols: np.ndarray,
    div: float = 0.0,
) -> HestonCalibrationResult:
    """Calibrate Heston (kappa, theta, xi, rho, v0) to a multi-expiry IV surface (n_taus x n_strikes)."""
    k_arr = np.asarray(strikes, dtype=float)
    t_arr = np.asarray(taus, dtype=float)
    v_mat = np.asarray(market_vols, dtype=float)

    atm_var = float(np.mean(v_mat) ** 2)
    x0 = np.array([2.0, atm_var, 0.45, -0.60, atm_var], dtype=float)
    lower = np.array([0.1, 0.002, 0.05, -0.95, 0.002], dtype=float)
    upper = np.array([15.0, 0.50, 2.0, 0.50, 0.50], dtype=float)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = HestonParams(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]))
        errs: list[float] = []
        for i, tau in enumerate(t_arr):
            for j, k in enumerate(k_arr):
                px = heston_price(spot, float(k), float(tau), rate, p, "call", div)
                try:
                    iv = implied_vol(px, spot, float(k), float(tau), rate, "call", div)
                except ValueError:
                    iv = v_mat[i, j] + 0.5
                errs.append(iv - v_mat[i, j])
        return np.asarray(errs, dtype=float)

    sol = least_squares(residuals, x0=x0, bounds=(lower, upper), method="trf", max_nfev=80)
    p_opt = HestonParams(
        float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), float(sol.x[3]), float(sol.x[4])
    )
    err_bps = residuals(sol.x) * 1e4
    return HestonCalibrationResult(
        params=p_opt,
        rmse_vol_bps=float(np.sqrt(np.mean(err_bps**2))),
        max_abs_err_bps=float(np.max(np.abs(err_bps))),
        feller_satisfied=p_opt.satisfies_feller,
    )


def calibrate_heston_scattered(
    spot: float,
    rate: float,
    strikes: np.ndarray,
    taus: np.ndarray,
    market_vols: np.ndarray,
    div: float = 0.0,
) -> HestonCalibrationResult:
    """Calibrate Heston (kappa, theta, xi, rho, v0) to arbitrary 1D scattered (K, T, IV) quotes."""
    k_arr = np.asarray(strikes, dtype=float)
    t_arr = np.asarray(taus, dtype=float)
    v_arr = np.asarray(market_vols, dtype=float)

    atm_var = float(np.median(v_arr) ** 2)
    x0 = np.array([2.5, atm_var, 0.55, -0.70, atm_var], dtype=float)
    lower = np.array([0.1, 0.002, 0.05, -0.98, 0.002], dtype=float)
    upper = np.array([15.0, 0.50, 2.5, 0.50, 0.50], dtype=float)

    def residuals(x: np.ndarray) -> np.ndarray:
        p = HestonParams(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]))
        errs = np.empty(len(k_arr), dtype=float)
        for idx in range(len(k_arr)):
            px = heston_price(spot, float(k_arr[idx]), float(t_arr[idx]), rate, p, "call", div)
            try:
                iv = implied_vol(px, spot, float(k_arr[idx]), float(t_arr[idx]), rate, "call", div)
            except ValueError:
                iv = float(v_arr[idx]) + 0.5
            errs[idx] = iv - float(v_arr[idx])
        return errs

    sol = least_squares(residuals, x0=x0, bounds=(lower, upper), method="trf", max_nfev=80)
    p_opt = HestonParams(
        float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), float(sol.x[3]), float(sol.x[4])
    )
    err_bps = residuals(sol.x) * 1e4
    return HestonCalibrationResult(
        params=p_opt,
        rmse_vol_bps=float(np.sqrt(np.mean(err_bps**2))),
        max_abs_err_bps=float(np.max(np.abs(err_bps))),
        feller_satisfied=p_opt.satisfies_feller,
    )


def simulate_heston_paths(
    spot0: float,
    tau: float,
    rate: float,
    params: HestonParams,
    n_paths: int = 2000,
    n_steps: int = 63,
    seed: int = 42,
    div: float = 0.0,
) -> HestonPaths:
    """Simulate correlated (S_t, v_t) paths via Full-Truncation Euler scheme (Lord et al. 2010)."""
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    sqrt_dt = np.sqrt(dt)
    times = np.linspace(0.0, tau, n_steps + 1)

    s = np.empty((n_paths, n_steps + 1), dtype=float)
    v = np.empty((n_paths, n_steps + 1), dtype=float)
    s[:, 0] = spot0
    v[:, 0] = params.v0

    rho = params.rho
    rho_orth = np.sqrt(max(1.0 - rho * rho, 0.0))

    for step in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + rho_orth * rng.standard_normal(n_paths)

        v_pos = np.maximum(v[:, step], 0.0)
        sqrt_v = np.sqrt(v_pos)

        # Log-Euler update for spot (guarantees S_t > 0)
        s[:, step + 1] = s[:, step] * np.exp(
            (rate - div - 0.5 * v_pos) * dt + sqrt_v * sqrt_dt * z1
        )
        # Full-truncation Euler for variance
        v[:, step + 1] = (
            v[:, step]
            + params.kappa * (params.theta - v_pos) * dt
            + params.xi * sqrt_v * sqrt_dt * z2
        )

    v = np.maximum(v, 1e-8)
    return HestonPaths(times=times, spot=s, variance=v)
