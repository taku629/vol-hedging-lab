"""Real-market option chain loader and multi-expiry SABR / Heston calibration."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from volhedge.heston import HestonCalibrationResult, calibrate_heston_scattered
from volhedge.sabr import SABRCalibrationResult, calibrate_sabr


@dataclass(frozen=True)
class OptionSurfaceData:
    """Loaded multi-expiry market option chain snapshot."""

    asof: str
    spot: float
    rate: float
    div: float
    expiries: list[str]
    taus: np.ndarray
    strikes: np.ndarray
    market_ivs: np.ndarray
    option_types: list[str]


@dataclass(frozen=True)
class RealSurfaceCalibrationReport:
    """Combined SABR (per-expiry) and Heston (global) calibration results on real data."""

    data: OptionSurfaceData
    sabr_by_expiry: dict[str, SABRCalibrationResult]
    heston: HestonCalibrationResult


def load_option_chain_csv(path: str | Path) -> OptionSurfaceData:
    """Load an option chain snapshot CSV (e.g. data/spy_option_chain.csv)."""
    p = Path(path)
    asof = ""
    spot = 0.0
    rate = 0.0
    div = 0.0
    expiries: list[str] = []
    taus: list[float] = []
    strikes: list[float] = []
    ivs: list[float] = []
    opt_types: list[str] = []

    with p.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            asof = row["asof"]
            spot = float(row["spot"])
            rate = float(row["rate"])
            div = float(row["div"])
            expiries.append(row["expiry"])
            taus.append(float(row["tau"]))
            strikes.append(float(row["strike"]))
            ivs.append(float(row["market_iv"]))
            opt_types.append(row["option_type"])

    return OptionSurfaceData(
        asof=asof,
        spot=spot,
        rate=rate,
        div=div,
        expiries=expiries,
        taus=np.array(taus, dtype=float),
        strikes=np.array(strikes, dtype=float),
        market_ivs=np.array(ivs, dtype=float),
        option_types=opt_types,
    )


def calibrate_real_surface(
    csv_path: str | Path,
    sabr_beta: float = 0.5,
) -> RealSurfaceCalibrationReport:
    """Calibrate per-expiry SABR and global Heston models to a real option chain CSV."""
    data = load_option_chain_csv(csv_path)
    unique_exps = sorted(set(data.expiries))
    sabr_results: dict[str, SABRCalibrationResult] = {}

    for exp in unique_exps:
        mask = np.array([e == exp for e in data.expiries], dtype=bool)
        tau = float(data.taus[mask][0])
        fwd = data.spot * np.exp((data.rate - data.div) * tau)
        sabr_results[exp] = calibrate_sabr(
            forward=fwd,
            strikes=data.strikes[mask],
            market_vols=data.market_ivs[mask],
            tau=tau,
            beta=sabr_beta,
        )

    heston_res = calibrate_heston_scattered(
        spot=data.spot,
        rate=data.rate,
        strikes=data.strikes,
        taus=data.taus,
        market_vols=data.market_ivs,
        div=data.div,
    )
    return RealSurfaceCalibrationReport(
        data=data,
        sabr_by_expiry=sabr_results,
        heston=heston_res,
    )
