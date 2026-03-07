#!/usr/bin/env python3
"""Backtest regime efficacy using bot-agnostic playbooks.

Goal:
- Use the regime labels produced from simple features
- Test whether regimes separate performance of generic styles:
  - Momentum (trend-following)
  - Mean reversion
  - Defensive / flat

This is NOT a price-direction predictor; it evaluates conditional performance.

MVP assumptions:
- TSLA only (default)
- Daily bars, next-day execution (signals at close -> entry next open approx via next close proxy)

Note: We use close-to-close returns as a proxy to keep the system simple.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def logret(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def realized_vol(close: pd.Series, n: int) -> pd.Series:
    return logret(close).rolling(n, min_periods=n).std() * np.sqrt(252)


def efficiency_ratio(close: pd.Series, n: int) -> pd.Series:
    change = close.diff(n).abs()
    volatility = close.diff().abs().rolling(n, min_periods=n).sum()
    return (change / volatility).clip(0, 1)


def compute_daily_regime(close: pd.Series) -> pd.DataFrame:
    """Compute daily regime labels using the same spirit as regime_switchboard.py."""

    out = pd.DataFrame(index=close.index)
    out["close"] = close

    out["sma200"] = sma(close, 200)
    out["er20"] = efficiency_ratio(close, 20)

    rv20 = realized_vol(close, 20)
    rv60 = realized_vol(close, 60)
    out["vol_shock"] = (rv20 / rv60).replace([np.inf, -np.inf], np.nan)

    valid = out["sma200"].notna() & out["er20"].notna()
    trend = np.where(out["close"] > out["sma200"], 1, -1)
    out["trend"] = pd.Series(trend, index=out.index).where(valid)

    def label_row(r):
        if pd.isna(r.trend) or pd.isna(r.er20):
            return None

        # base
        if r.er20 >= 0.45:
            base = "TREND_UP" if r.trend > 0 else "TREND_DOWN"
        else:
            base = "CHOP"

        # overlay
        overlay = "NORMAL"
        if not pd.isna(r.vol_shock) and r.vol_shock >= 1.35:
            overlay = "HIGH_VOL"
        elif not pd.isna(r.vol_shock) and r.vol_shock <= 0.85:
            overlay = "LOW_VOL"

        return base if overlay == "NORMAL" else f"{base}+{overlay}"

    out["regime"] = out.apply(label_row, axis=1)

    # convenience buckets
    out["base"] = out["regime"].str.replace(r"\+.*$", "", regex=True)
    out["overlay"] = out["regime"].where(out["regime"].str.contains("\+"), None)
    out.loc[out["overlay"].notna(), "overlay"] = out.loc[out["overlay"].notna(), "regime"].str.replace(r"^.*\+", "", regex=True)

    return out


@dataclass
class Metrics:
    days: int
    mean_daily: float
    vol_daily: float
    sharpe_like: float
    total_return: float
    max_drawdown: float


def _equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns.fillna(0)).cumprod()


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1
    return float(dd.min())


def metrics(returns: pd.Series) -> Metrics:
    r = returns.dropna()
    if len(r) == 0:
        return Metrics(0, np.nan, np.nan, np.nan, np.nan, np.nan)
    eq = _equity_curve(r)
    m = float(r.mean())
    v = float(r.std())
    sharpe_like = float(m / v * np.sqrt(252)) if v > 0 else np.nan
    tot = float(eq.iloc[-1] - 1)
    mdd = _max_drawdown(eq)
    return Metrics(len(r), m, v, sharpe_like, tot, mdd)


def playbook_returns(close: pd.Series) -> pd.DataFrame:
    """Generate returns for generic playbooks using close-to-close proxies."""

    df = pd.DataFrame(index=close.index)
    # next-day close-to-close return proxy
    df["ret_next"] = close.pct_change().shift(-1)

    # Features for playbooks
    df["mom20"] = close.pct_change(20)
    df["z5"] = (close / sma(close, 5)) - 1

    # Momentum proxy: if 20D momentum positive, be long next day; else flat
    df["pos_momentum"] = (df["mom20"] > 0).astype(int)

    # Mean reversion proxy: if price stretched above 5D SMA by > +2%, short next day; if below by < -2%, long next day; else flat
    df["pos_meanrev"] = 0
    df.loc[df["z5"] < -0.02, "pos_meanrev"] = 1
    df.loc[df["z5"] > 0.02, "pos_meanrev"] = -1

    df["r_momentum"] = df["pos_momentum"] * df["ret_next"]
    df["r_meanrev"] = df["pos_meanrev"] * df["ret_next"]
    df["r_flat"] = 0.0

    return df


def summarize_by_regime(df: pd.DataFrame, returns_col: str) -> pd.DataFrame:
    rows = []
    for key, g in df.dropna(subset=["regime"]).groupby("regime"):
        m = metrics(g[returns_col])
        rows.append(
            {
                "regime": key,
                "days": m.days,
                "total_return": m.total_return,
                "max_drawdown": m.max_drawdown,
                "sharpe_like": m.sharpe_like,
                "mean_daily": m.mean_daily,
            }
        )
    out = pd.DataFrame(rows).sort_values(["days"], ascending=False)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="TSLA")
    ap.add_argument("--months", type=int, default=12)
    args = ap.parse_args()

    end = pd.Timestamp.now().normalize()  # tz-naive
    start = end - pd.DateOffset(months=max(args.months + 10, 14))  # warmup for SMA200 etc

    px = yf.download(args.symbol, start=str(start.date()), end=str(end.date()), auto_adjust=True, progress=False)
    close = px["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()

    reg = compute_daily_regime(close)
    pb = playbook_returns(close)

    df = reg.join(pb, how="inner")

    # focus window
    cut = end - pd.DateOffset(months=args.months)
    df = df[df.index >= cut]

    # overall metrics
    overall = {
        "momentum": metrics(df["r_momentum"]),
        "meanrev": metrics(df["r_meanrev"]),
        "flat": metrics(df["r_flat"]),
        "buy_hold": metrics(df["ret_next"]),
    }

    def fmt(m: Metrics) -> str:
        return f"days={m.days} tot={m.total_return:+.1%} mdd={m.max_drawdown:+.1%} sharpe~={m.sharpe_like:.2f}"

    print(f"Backtest window: {cut.date()} → {end.date()}  (symbol {args.symbol})")
    print("Overall:")
    for k, v in overall.items():
        print(f"- {k:9s} {fmt(v)}")

    print("\nBy regime (Momentum):")
    print(summarize_by_regime(df, "r_momentum").head(12).to_string(index=False))

    print("\nBy regime (MeanReversion):")
    print(summarize_by_regime(df, "r_meanrev").head(12).to_string(index=False))

    # quick separation check: avg returns by base regime
    base_sep = df.dropna(subset=["base"]).groupby("base")[["r_momentum", "r_meanrev", "ret_next"]].mean().sort_index()
    print("\nAvg next-day returns by BASE regime (daily means):")
    print(base_sep.to_string())

    print("\nGenerated:", datetime.now().strftime("%Y-%m-%d %H:%M"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
