"""Black-Scholes-Merton pricing, 1st & 2nd order analytic Greeks, and implied volatility inversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class BSGreeks:
    """Analytic 1st and 2nd order Black-Scholes-Merton Greeks."""

    price: float
    delta: float
    gamma: float
    vega: float  # dV / d(sigma)
    theta: float  # dV / dt (per year, negative for long options)
    vanna: float  # d^2 V / (dS dsigma)
    volga: float  # d^2 V / d(sigma)^2
    charm: float  # -dDelta / dT = dDelta / dt (per year)


def bs_price(
    spot: float,
    strike: float,
    tau: float,
    rate: float,
    vol: float,
    option_type: OptionType = "call",
    div: float = 0.0,
) -> float:
    """Exact Black-Scholes-Merton European option price."""
    if tau <= 1e-12 or vol <= 1e-12:
        intrinsic = max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
        return float(intrinsic)

    sqrt_t = np.sqrt(tau)
    d1 = (np.log(spot / strike) + (rate - div + 0.5 * vol * vol) * tau) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    df_r = np.exp(-rate * tau)
    df_q = np.exp(-div * tau)

    if option_type == "call":
        return float(spot * df_q * norm.cdf(d1) - strike * df_r * norm.cdf(d2))
    return float(strike * df_r * norm.cdf(-d2) - spot * df_q * norm.cdf(-d1))


def bs_greeks(
    spot: float,
    strike: float,
    tau: float,
    rate: float,
    vol: float,
    option_type: OptionType = "call",
    div: float = 0.0,
) -> BSGreeks:
    """Compute exact 1st & 2nd order BSM Greeks (Delta, Gamma, Vega, Theta, Vanna, Volga, Charm)."""
    if tau <= 1e-10 or vol <= 1e-10:
        intrinsic = max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
        if option_type == "call":
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return BSGreeks(float(intrinsic), delta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    sqrt_t = np.sqrt(tau)
    d1 = (np.log(spot / strike) + (rate - div + 0.5 * vol * vol) * tau) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    df_r = np.exp(-rate * tau)
    df_q = np.exp(-div * tau)
    pdf_d1 = float(norm.pdf(d1))

    if option_type == "call":
        price = float(spot * df_q * norm.cdf(d1) - strike * df_r * norm.cdf(d2))
        delta = float(df_q * norm.cdf(d1))
        theta = float(
            -(spot * df_q * pdf_d1 * vol) / (2.0 * sqrt_t)
            - rate * strike * df_r * norm.cdf(d2)
            + div * spot * df_q * norm.cdf(d1)
        )
        charm = float(
            div * df_q * norm.cdf(d1)
            - df_q * pdf_d1 * (2.0 * (rate - div) * tau - d2 * vol * sqrt_t) / (2.0 * tau * vol * sqrt_t)
        )
    else:
        price = float(strike * df_r * norm.cdf(-d2) - spot * df_q * norm.cdf(-d1))
        delta = float(df_q * (norm.cdf(d1) - 1.0))
        theta = float(
            -(spot * df_q * pdf_d1 * vol) / (2.0 * sqrt_t)
            + rate * strike * df_r * norm.cdf(-d2)
            - div * spot * df_q * norm.cdf(-d1)
        )
        charm = float(
            -div * df_q * norm.cdf(-d1)
            - df_q * pdf_d1 * (2.0 * (rate - div) * tau - d2 * vol * sqrt_t) / (2.0 * tau * vol * sqrt_t)
        )

    gamma = float((df_q * pdf_d1) / (spot * vol * sqrt_t))
    vega = float(spot * df_q * pdf_d1 * sqrt_t)
    vanna = float(-df_q * pdf_d1 * d2 / vol)
    volga = float(vega * d1 * d2 / vol)

    return BSGreeks(
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        vanna=vanna,
        volga=volga,
        charm=charm,
    )


def implied_vol(
    market_price: float,
    spot: float,
    strike: float,
    tau: float,
    rate: float,
    option_type: OptionType = "call",
    div: float = 0.0,
) -> float:
    """Invert Black-Scholes price to implied volatility via Brent's method."""
    if tau <= 1e-10:
        raise ValueError("Cannot invert implied volatility at tau <= 0.")
    df_r = np.exp(-rate * tau)
    df_q = np.exp(-div * tau)
    if option_type == "call":
        lower = max(spot * df_q - strike * df_r, 0.0)
        upper = spot * df_q
    else:
        lower = max(strike * df_r - spot * df_q, 0.0)
        upper = strike * df_r

    if market_price <= lower + 1e-12 or market_price >= upper - 1e-12:
        raise ValueError(
            f"Price {market_price:.6f} outside no-arbitrage bounds ({lower:.6f}, {upper:.6f})."
        )

    def obj(sigma: float) -> float:
        return bs_price(spot, strike, tau, rate, sigma, option_type, div) - market_price

    return float(brentq(obj, 1e-5, 5.0, xtol=1e-10, rtol=1e-10))
