"""Fetch a clean, liquid SPY option chain snapshot via yfinance for real-market calibration."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yfinance as yf

from volhedge.bs import implied_vol


def main() -> None:
    ticker = yf.Ticker("SPY")
    spot = float(ticker.history(period="5d")["Close"].iloc[-1])
    now = datetime.now(timezone.utc).date()
    rate = 0.043
    div = 0.012

    # Select 4 well-spaced expiries near 30d, 60d, 90d, 180d
    target_days = [30, 60, 90, 180]
    exps = []
    for exp_str in ticker.options:
        d = datetime.strptime(exp_str, "%Y-%m-%d").date()
        days = (d - now).days
        if days >= 20:
            exps.append((exp_str, days))

    chosen: list[tuple[str, int]] = []
    used = set()
    for td in target_days:
        best = min((e for e in exps if e[0] not in used), key=lambda e: abs(e[1] - td))
        chosen.append(best)
        used.add(best[0])

    rows: list[dict[str, object]] = []
    for exp_str, days in chosen:
        tau = days / 365.0
        forward = spot * np.exp((rate - div) * tau)
        ch = ticker.option_chain(exp_str)

        # Use OTM puts for K < F and OTM calls for K >= F (institutional standard)
        for opt_type, df in [("put", ch.puts), ("call", ch.calls)]:
            for _, r in df.iterrows():
                k = float(r["strike"])
                if opt_type == "put" and k >= forward:
                    continue
                if opt_type == "call" and k < forward:
                    continue
                m = k / spot
                if not (0.88 <= m <= 1.12):
                    continue
                bid = float(r["bid"]) if np.isfinite(r["bid"]) else 0.0
                ask = float(r["ask"]) if np.isfinite(r["ask"]) else 0.0
                oi = int(r["openInterest"]) if np.isfinite(r["openInterest"]) else 0
                if bid <= 0.10 or ask <= bid or (ask - bid) / (0.5 * (bid + ask)) > 0.15 or oi < 100:
                    continue
                mid = 0.5 * (bid + ask)
                try:
                    iv = implied_vol(mid, spot, k, tau, rate, option_type=opt_type, div=div)
                except ValueError:
                    continue
                if not (0.05 <= iv <= 0.80):
                    continue
                rows.append(
                    {
                        "asof": now.isoformat(),
                        "expiry": exp_str,
                        "tau": round(tau, 6),
                        "spot": round(spot, 4),
                        "rate": rate,
                        "div": div,
                        "option_type": opt_type,
                        "strike": round(k, 2),
                        "bid": round(bid, 4),
                        "ask": round(ask, 4),
                        "mid": round(mid, 4),
                        "market_iv": round(iv, 6),
                        "open_interest": oi,
                    }
                )

    # Subsample evenly per expiry (up to 15 strikes per expiry) for clean, fast calibration
    filtered: list[dict[str, object]] = []
    for exp_str, _ in chosen:
        sub = sorted([x for x in rows if x["expiry"] == exp_str], key=lambda x: float(x["strike"]))
        if len(sub) > 15:
            idx = np.linspace(0, len(sub) - 1, 15, dtype=int)
            sub = [sub[i] for i in idx]
        filtered.extend(sub)

    out_path = Path("data/spy_option_chain.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filtered[0].keys()))
        writer.writeheader()
        writer.writerows(filtered)

    print(f"Saved {len(filtered)} SPY option quotes across {len(chosen)} expiries to {out_path} (spot={spot:.2f})")
    for exp_str, days in chosen:
        cnt = sum(1 for x in filtered if x["expiry"] == exp_str)
        print(f"  {exp_str} ({days}d): {cnt} quotes")


if __name__ == "__main__":
    main()
