#!/usr/bin/env python3
"""Export daily STYLE/RISK history for a symbol (Switchboard DEFAULT v1).

This is the source-of-truth label stream for regime-gated backtests.

Output columns:
- date (YYYY-MM-DD)
- style (TREND|MEANREV|DEFENSIVE)
- risk (NORMAL|REDUCED|OFF)
- rv20_z (float)

Usage:
  cd regime-switchboard
  python3 export_daily_labels.py --symbol TSLA --start 2025-01-01 --end 2026-03-04 --out out/tsla_labels.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

# Optional Alpaca source (preferred for up-to-date daily bars)
try:
    from vp_bot.data.alpaca import AlpacaDataProvider  # vp-bot-swing
except Exception:  # pragma: no cover
    AlpacaDataProvider = None


def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _logret(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def _realized_vol(close: pd.Series, n: int) -> pd.Series:
    r = _logret(close)
    return r.rolling(n, min_periods=n).std() * np.sqrt(252)


def _efficiency_ratio(close: pd.Series, n: int) -> pd.Series:
    change = close.diff(n).abs()
    volatility = close.diff().abs().rolling(n, min_periods=n).sum()
    return (change / volatility).clip(0, 1)


def tail_risk_proxy(r: pd.Series, q: float = 0.10) -> float:
    """Tail risk proxy: magnitude of CVaR_q (expected loss in worst q fraction).

    Returns a positive number (bigger = worse).
    """
    x = r.dropna().to_numpy(dtype=float)
    if len(x) < 30:
        return float("nan")
    x = np.sort(x)
    k = max(1, int(np.floor(len(x) * q)))
    cvar = float(np.mean(x[:k]))  # negative if there are losses
    return float(max(0.0, -cvar))


def pick_style_knn(
    train: pd.DataFrame,
    x: np.ndarray,
    *,
    k: int,
    lam: float,
    defensive_hurdle: float,
    cvar_q: float,
    weights: np.ndarray,
) -> str:
    feats = train[["f_trend", "f_er", "f_volshock", "f_rv20"]].to_numpy(dtype=float)
    ok = np.isfinite(feats).all(axis=1) & np.isfinite(x).all()
    if not ok.any():
        return "DEFENSIVE"

    feats = feats[ok]
    sub = train.loc[train.index[ok]]

    d = np.linalg.norm((feats - x) * weights, axis=1)
    idx = np.argsort(d)[:k]
    nn = sub.iloc[idx]

    scores: dict[str, float] = {}
    mus: dict[str, float] = {}
    tail: dict[str, float] = {}

    for style, col in {"TREND": "r_trend", "MEANREV": "r_meanrev", "DEFENSIVE": "r_defensive"}.items():
        r = nn[col]
        mu = float(r.mean())
        risk = tail_risk_proxy(r, q=cvar_q)
        if np.isnan(risk):
            risk = float(r.std())
        mus[style] = mu
        tail[style] = risk
        scores[style] = mu - lam * risk

    best_risky = max(scores["TREND"], scores["MEANREV"])
    if scores["DEFENSIVE"] < best_risky + defensive_hurdle:
        scores.pop("DEFENSIVE", None)

    # Participation bias (from walkforward_selector.py)
    if "DEFENSIVE" in scores:
        best_mu_risky = max(mus["TREND"], mus["MEANREV"])
        best_tail_risky = min(tail["TREND"], tail["MEANREV"])
        if best_mu_risky > 0 and best_tail_risky < 0.02:
            scores.pop("DEFENSIVE", None)

    return max(scores.items(), key=lambda kv: kv[1])[0]


@dataclass(frozen=True)
class Params:
    # SWITCHBOARD_DEFAULT v1 (from SWITCHBOARD_DEFAULTS.md)
    train_days: int = 252
    k: int = 25
    target_dd: float = 0.15  # used only to derive lam (same heuristic as harness)
    defensive_hurdle: float = 0.002
    cvar_q: float = 0.05

    w_trend: float = 1.0
    w_er: float = 4.0
    w_volshock: float = 1.0
    w_rv20: float = 1.0

    reduced_z: float = 1.0
    off_z: float = 2.5


def compute_daily_labels(
    *,
    symbol: str,
    start: str,
    end: str,
    lookback_years: int = 10,
    params: Params | None = None,
    source: str = "alpaca",
) -> pd.DataFrame:
    params = params or Params()

    end_ts = pd.Timestamp(end)
    start_ts = pd.Timestamp(start)
    dl_start = (start_ts - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")

    source = str(source or "alpaca").lower()

    close: pd.Series

    if source == "alpaca":
        if AlpacaDataProvider is None:
            raise RuntimeError(
                "AlpacaDataProvider import failed. Run with PYTHONPATH=../vp-bot-swing/src (or use --source yfinance)."
            )
        provider = AlpacaDataProvider.from_env()
        df_day = provider.get_stock_bars(symbol=symbol, start=dl_start, end=str(end_ts.date()), timeframe="1Day")
        if df_day.empty:
            raise RuntimeError("No data returned from Alpaca")

        # Use NY date as the index
        ts_local = df_day["timestamp"].dt.tz_convert("America/New_York")
        df_day = df_day.assign(date=ts_local.dt.date)
        close = df_day.groupby("date")["close"].last()
        close.index = pd.to_datetime(close.index)
        close = close.sort_index().dropna().astype(float)

    elif source in ("yf", "yfinance"):
        px = yf.download(symbol, start=dl_start, end=str(end_ts.date()), auto_adjust=True, progress=False)
        if px.empty:
            raise RuntimeError("No data returned from yfinance")

        close = px["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna().astype(float)

    else:
        raise ValueError(f"Unknown source: {source} (use alpaca|yfinance)")

    df = pd.DataFrame(index=close.index)
    df["close"] = close
    df["ret_next"] = close.pct_change().shift(-1)

    df["mom20"] = close.pct_change(20)
    df["z5"] = (close / _sma(close, 5)) - 1
    df["pos_trend"] = (df["mom20"] > 0).astype(int)

    df["pos_meanrev"] = 0
    df.loc[df["z5"] < -0.02, "pos_meanrev"] = 1
    df.loc[df["z5"] > 0.02, "pos_meanrev"] = -1

    df["r_trend"] = df["pos_trend"] * df["ret_next"]
    df["r_meanrev"] = df["pos_meanrev"] * df["ret_next"]
    df["r_defensive"] = 0.0

    df["sma200"] = _sma(close, 200)
    df["er20"] = _efficiency_ratio(close, 20)
    df["rv20"] = _realized_vol(close, 20)
    df["rv60"] = _realized_vol(close, 60)
    df["vol_shock"] = (df["rv20"] / df["rv60"]).replace([np.inf, -np.inf], np.nan)

    feat = pd.DataFrame(index=df.index)
    feat["f_trend"] = (close / df["sma200"] - 1)
    feat["f_er"] = df["er20"]
    feat["f_volshock"] = df["vol_shock"]
    feat["f_rv20"] = df["rv20"]

    for c in feat.columns:
        mu = feat[c].expanding(min_periods=200).mean()
        sd = feat[c].expanding(min_periods=200).std().replace(0, np.nan)
        df[c] = (feat[c] - mu) / sd

    lam = 2.0 / max(float(params.target_dd), 0.05)
    weights = np.array([params.w_trend, params.w_er, params.w_volshock, params.w_rv20], dtype=float)

    styles: list[str | None] = []
    risks: list[str | None] = []

    for i, (_, row) in enumerate(df.iterrows()):
        if i < int(params.train_days):
            styles.append(None)
            risks.append(None)
            continue

        train = df.iloc[i - int(params.train_days) : i]
        x = row[["f_trend", "f_er", "f_volshock", "f_rv20"]].to_numpy(dtype=float)

        style = pick_style_knn(
            train,
            x,
            k=int(params.k),
            lam=float(lam),
            defensive_hurdle=float(params.defensive_hurdle),
            cvar_q=float(params.cvar_q),
            weights=weights,
        )

        risk = "NORMAL"
        if np.isfinite(row["f_rv20"]) and float(row["f_rv20"]) >= float(params.reduced_z):
            risk = "REDUCED"
        if np.isfinite(row["f_rv20"]) and float(row["f_rv20"]) >= float(params.off_z):
            style = "DEFENSIVE"
            risk = "OFF"

        styles.append(style)
        risks.append(risk)

    df["style"] = styles
    df["risk"] = risks

    out = df.dropna(subset=["style"]).copy()
    out = out.loc[(out.index >= start_ts) & (out.index < end_ts)].copy()

    out["date"] = out.index.date
    out = out.reset_index(drop=True)[["date", "style", "risk", "f_rv20"]]
    out = out.rename(columns={"f_rv20": "rv20_z"})
    out["date"] = out["date"].astype(str)
    return out


def main() -> int:
    # Load local Alpaca creds if present (avoids relying on caller shell env)
    load_dotenv(dotenv_path="../vp-bot-swing/.env", override=False)
    load_dotenv(dotenv_path="../alpaca-swing-lab/.env", override=False)

    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="TSLA")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", default="out/daily_labels.csv")
    ap.add_argument("--lookback-years", type=int, default=10)
    ap.add_argument("--source", default="alpaca", choices=["alpaca", "yfinance", "yf"], help="Daily bar source")
    args = ap.parse_args()

    df = compute_daily_labels(
        symbol=str(args.symbol).upper(),
        start=str(args.start),
        end=str(args.end),
        lookback_years=int(args.lookback_years),
        source=str(args.source),
    )

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outp, index=False)
    print(f"Wrote {len(df)} rows -> {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
