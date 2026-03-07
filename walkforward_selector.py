#!/usr/bin/env python3
"""Walk-forward regime selector (TSLA).

Purpose
- Choose STYLE each day (TREND / MEANREV / DEFENSIVE) using only past data.
- Score styles with drawdown-aware objective targeting a max-DD budget (default 15%).

How it works (MVP)
- Compute daily regime features.
- For each day t after warmup:
  - Use trailing `train_days` window to estimate conditional performance of each style
    for "similar" days (kNN in feature space).
  - Compute style scores = mean_return - lam * abs(mean_drawdown_proxy)
  - Pick max score. Apply risk throttle if predicted vol high.

Notes
- Uses close-to-close next-day returns as proxy.
- Costs in bps applied on active days.

This is a research harness; we will iterate.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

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


@dataclass
class Metrics:
    days: int
    total_return: float
    max_drawdown: float
    sharpe_like: float


def equity_curve(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).cumprod()


def max_drawdown(eq: pd.Series) -> float:
    peak = eq.cummax()
    dd = eq / peak - 1
    return float(dd.min())


def metrics(r: pd.Series) -> Metrics:
    r = r.dropna()
    if len(r) == 0:
        return Metrics(0, np.nan, np.nan, np.nan)
    eq = equity_curve(r)
    m = float(r.mean())
    v = float(r.std())
    sharpe = float(m / v * np.sqrt(252)) if v > 0 else np.nan
    return Metrics(int(len(r)), float(eq.iloc[-1] - 1), max_drawdown(eq), sharpe)


def apply_costs(r: pd.Series, bps: float) -> pd.Series:
    if bps <= 0:
        return r
    cost = bps / 10000.0
    traded = r != 0
    return r - cost * traded.astype(float)


def make_frame(symbol: str, months: int) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp.now().normalize()
    start = end - pd.DateOffset(months=max(months + 18, 36))

    px = yf.download(symbol, start=str(start.date()), end=str(end.date()), auto_adjust=True, progress=False)
    close = px["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()

    df = pd.DataFrame(index=close.index)
    df["close"] = close

    # target return proxy
    df["ret_next"] = close.pct_change().shift(-1)

    # playbook positions
    df["mom20"] = close.pct_change(20)
    df["z5"] = (close / sma(close, 5)) - 1
    df["pos_trend"] = (df["mom20"] > 0).astype(int)

    df["pos_meanrev"] = 0
    df.loc[df["z5"] < -0.02, "pos_meanrev"] = 1
    df.loc[df["z5"] > 0.02, "pos_meanrev"] = -1

    df["r_trend"] = df["pos_trend"] * df["ret_next"]
    df["r_meanrev"] = df["pos_meanrev"] * df["ret_next"]
    df["r_defensive"] = 0.0

    # features
    df["sma200"] = sma(close, 200)
    df["er20"] = efficiency_ratio(close, 20)
    df["rv20"] = realized_vol(close, 20)
    df["rv60"] = realized_vol(close, 60)
    df["vol_shock"] = (df["rv20"] / df["rv60"]).replace([np.inf, -np.inf], np.nan)

    # normalized features for distance calc
    feat = pd.DataFrame(index=df.index)
    feat["f_trend"] = (close / df["sma200"] - 1)
    feat["f_er"] = df["er20"]
    feat["f_volshock"] = df["vol_shock"]
    feat["f_rv20"] = df["rv20"]

    # z-score features using expanding stats (to avoid future leak)
    for c in feat.columns:
        mu = feat[c].expanding(min_periods=200).mean()
        sd = feat[c].expanding(min_periods=200).std().replace(0, np.nan)
        df[c] = (feat[c] - mu) / sd

    return df, end, (end - pd.DateOffset(months=months))


def tail_risk_proxy(r: pd.Series, q: float = 0.10) -> float:
    """Tail risk proxy: magnitude of CVaR_q (expected loss in worst q fraction).

    Returns a positive number (bigger = worse).
    """
    x = r.dropna().to_numpy(dtype=float)
    if len(x) < 30:
        return np.nan
    x = np.sort(x)
    k = max(1, int(np.floor(len(x) * q)))
    cvar = float(np.mean(x[:k]))  # will be negative if there are losses
    return float(max(0.0, -cvar))


def pick_style_knn(train: pd.DataFrame, x: np.ndarray, k: int, lam: float, defensive_hurdle: float) -> str:
    feats = train[["f_trend", "f_er", "f_volshock", "f_rv20"]].to_numpy(dtype=float)
    # rows with nan are unusable
    ok = np.isfinite(feats).all(axis=1) & np.isfinite(x).all()
    if not ok.any():
        return "DEFENSIVE"

    feats = feats[ok]
    sub = train.loc[train.index[ok]]

    d = np.linalg.norm(feats - x, axis=1)
    idx = np.argsort(d)[:k]
    nn = sub.iloc[idx]

    # estimate scores
    scores = {}
    mus = {}
    tail = {}
    for style, col in {
        "TREND": "r_trend",
        "MEANREV": "r_meanrev",
        "DEFENSIVE": "r_defensive",
    }.items():
        r = nn[col]
        mu = float(r.mean())
        risk = tail_risk_proxy(r, q=0.10)
        if np.isnan(risk):
            risk = float(r.std())
        mus[style] = mu
        tail[style] = risk
        scores[style] = mu - lam * risk

    # Defensive hurdle: only choose DEFENSIVE if it beats the best risky style by at least `defensive_hurdle`
    best_risky = max(scores["TREND"], scores["MEANREV"])
    if scores["DEFENSIVE"] < best_risky + defensive_hurdle:
        scores.pop("DEFENSIVE", None)

    # Participation bias: if at least one risky style has positive mean in the neighbor set,
    # avoid DEFENSIVE unless tail risk is meaningfully worse.
    if "DEFENSIVE" in scores:
        best_mu_risky = max(mus["TREND"], mus["MEANREV"])
        best_tail_risky = min(tail["TREND"], tail["MEANREV"])  # smaller tail risk is better
        # if risky has positive expectancy and tail isn't screaming, drop defensive
        if best_mu_risky > 0 and best_tail_risky < 0.02:
            scores.pop("DEFENSIVE", None)

    return max(scores.items(), key=lambda kv: kv[1])[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="TSLA")
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--train_days", type=int, default=252)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--target_dd", type=float, default=0.15)
    ap.add_argument("--defensive_hurdle", type=float, default=0.0002, help="Min score edge required to allow DEFENSIVE (daily return units)")
    ap.add_argument("--cost_bps", type=float, default=2.0)
    args = ap.parse_args()

    df, end, cut = make_frame(args.symbol, args.months)

    # map target_dd to lambda (heuristic)
    # bigger lambda => more risk averse
    lam = 2.0 / max(args.target_dd, 0.05)

    styles = []
    risks = []

    for i, (ts, row) in enumerate(df.iterrows()):
        if i < args.train_days:
            styles.append(None)
            risks.append(None)
            continue

        train = df.iloc[i - args.train_days : i]
        x = row[["f_trend", "f_er", "f_volshock", "f_rv20"]].to_numpy(dtype=float)

        style = pick_style_knn(train, x, args.k, lam, args.defensive_hurdle)

        # risk throttle: if current rv20 zscore high => reduced
        risk = "NORMAL"
        if np.isfinite(row["f_rv20"]) and row["f_rv20"] >= 1.0:
            risk = "REDUCED"
        if np.isfinite(row["f_rv20"]) and row["f_rv20"] >= 2.0:
            style = "DEFENSIVE"
            risk = "OFF"

        styles.append(style)
        risks.append(risk)

    df["style"] = styles
    df["risk"] = risks

    # build selector returns
    df["r_selector_raw"] = 0.0
    df.loc[df.style == "TREND", "r_selector_raw"] = df.loc[df.style == "TREND", "r_trend"]
    df.loc[df.style == "MEANREV", "r_selector_raw"] = df.loc[df.style == "MEANREV", "r_meanrev"]
    df.loc[df.style == "DEFENSIVE", "r_selector_raw"] = df.loc[df.style == "DEFENSIVE", "r_defensive"]

    df.loc[df.risk == "REDUCED", "r_selector_raw"] *= 0.5
    df.loc[df.risk == "OFF", "r_selector_raw"] = 0.0

    df["r_selector"] = apply_costs(df["r_selector_raw"], args.cost_bps)
    df["r_trend_c"] = apply_costs(df["r_trend"], args.cost_bps)
    df["r_meanrev_c"] = apply_costs(df["r_meanrev"], args.cost_bps)

    # remove warmup and focus on last `months`
    out = df.dropna(subset=["style"]).copy()
    out = out[out.index >= cut]

    print(f"Walk-forward KNN selector  symbol={args.symbol}  window={cut.date()}→{end.date()}  train_days={args.train_days}  k={args.k}  target_dd={args.target_dd:.0%}  lam={lam:.2f}  defensive_hurdle={args.defensive_hurdle:.4%}  cost_bps={args.cost_bps}")

    for name, col in [
        ("selector", "r_selector"),
        ("trend", "r_trend_c"),
        ("meanrev", "r_meanrev_c"),
        ("buy_hold", "ret_next"),
    ]:
        m = metrics(out[col])
        print(f"- {name:8s} days={m.days:3d} tot={m.total_return:+.1%} mdd={m.max_drawdown:+.1%} sharpe~={m.sharpe_like:5.2f}")

    print("\nMix:")
    print(out["style"].value_counts().to_string())
    print("\nRisk:")
    print(out["risk"].value_counts().to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
