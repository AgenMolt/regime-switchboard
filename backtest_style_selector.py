#!/usr/bin/env python3
"""Regime Switchboard — efficacy backtest for BOT SELECTION.

We evaluate whether regime features separate which *style* works best.

Styles (generic proxies):
- TREND: momentum proxy (long when 20D momentum > 0)
- MEANREV: fade +/- 2% stretch vs 5D SMA (long below, short above)
- DEFENSIVE: flat (0 exposure) OR reduced exposure (optional later)

We compute WEEKLY bias + DAILY overlay and output a recommended style per day.
Then we compare:
- oracle best style (ex-post max return of the 3 that day)
- selector style (ex-ante based on regime)
- always-trend, always-meanrev, buy&hold

Returns are close-to-close next-day proxy for simplicity.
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
    mean_daily: float


def equity_curve(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).cumprod()


def max_drawdown(eq: pd.Series) -> float:
    peak = eq.cummax()
    dd = eq / peak - 1
    return float(dd.min())


def metrics(r: pd.Series) -> Metrics:
    r = r.dropna()
    if len(r) == 0:
        return Metrics(0, np.nan, np.nan, np.nan, np.nan)
    eq = equity_curve(r)
    m = float(r.mean())
    v = float(r.std())
    sharpe = float(m / v * np.sqrt(252)) if v > 0 else np.nan
    return Metrics(int(len(r)), float(eq.iloc[-1] - 1), max_drawdown(eq), sharpe, m)


def playbook_returns(close: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(index=close.index)
    df["ret_next"] = close.pct_change().shift(-1)

    df["mom20"] = close.pct_change(20)
    df["z5"] = (close / sma(close, 5)) - 1

    df["pos_trend"] = (df["mom20"] > 0).astype(int)

    df["pos_meanrev"] = 0
    df.loc[df["z5"] < -0.02, "pos_meanrev"] = 1
    df.loc[df["z5"] > 0.02, "pos_meanrev"] = -1

    df["r_trend"] = df["pos_trend"] * df["ret_next"]
    df["r_meanrev"] = df["pos_meanrev"] * df["ret_next"]
    df["r_defensive"] = 0.0

    return df


def compute_regimes(close: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=close.index)
    out["close"] = close

    # Daily features
    out["sma200"] = sma(close, 200)
    out["er20"] = efficiency_ratio(close, 20)
    out["rv20"] = realized_vol(close, 20)
    out["rv60"] = realized_vol(close, 60)
    out["vol_shock_d"] = (out["rv20"] / out["rv60"]).replace([np.inf, -np.inf], np.nan)

    valid_d = out["sma200"].notna() & out["er20"].notna()
    out["trend_d"] = pd.Series(np.where(out["close"] > out["sma200"], 1, -1), index=out.index).where(valid_d)

    out["base_d"] = None
    out.loc[valid_d & (out["er20"] >= 0.45) & (out["trend_d"] > 0), "base_d"] = "TREND_UP"
    out.loc[valid_d & (out["er20"] >= 0.45) & (out["trend_d"] < 0), "base_d"] = "TREND_DOWN"
    out.loc[valid_d & (out["er20"] < 0.45), "base_d"] = "CHOP"

    out["overlay_d"] = "NORMAL"
    out.loc[out["vol_shock_d"].notna() & (out["vol_shock_d"] >= 1.35), "overlay_d"] = "HIGH_VOL"
    out.loc[out["vol_shock_d"].notna() & (out["vol_shock_d"] <= 0.85), "overlay_d"] = "LOW_VOL"

    # Weekly bias features (computed on weekly bars, then forward-filled to days)
    w = close.resample("W-FRI").last().dropna()
    sma50w = sma(w, 50)
    er10w = efficiency_ratio(w, 10)
    rv6w = realized_vol(w, 6)
    rv18w = realized_vol(w, 18)
    vol_shock_w = (rv6w / rv18w).replace([np.inf, -np.inf], np.nan)

    base_w = pd.Series(index=w.index, dtype=object)
    valid_w = sma50w.notna() & er10w.notna()
    trend_w = pd.Series(np.where(w > sma50w, 1, -1), index=w.index).where(valid_w)
    base_w.loc[valid_w & (er10w >= 0.45) & (trend_w > 0)] = "TREND_UP"
    base_w.loc[valid_w & (er10w >= 0.45) & (trend_w < 0)] = "TREND_DOWN"
    base_w.loc[valid_w & (er10w < 0.45)] = "CHOP"

    overlay_w = pd.Series("NORMAL", index=w.index)
    overlay_w.loc[vol_shock_w.notna() & (vol_shock_w >= 1.25)] = "HIGH_VOL"
    overlay_w.loc[vol_shock_w.notna() & (vol_shock_w <= 0.85)] = "LOW_VOL"

    # forward-fill weekly labels onto daily index
    out["base_w"] = base_w.reindex(out.index, method="ffill")
    out["overlay_w"] = overlay_w.reindex(out.index, method="ffill")

    return out


def select_style(row) -> tuple[str, str]:
    """Return (STYLE, RISK)."""

    # Default from weekly
    style = "TREND" if (row.base_w and str(row.base_w).startswith("TREND")) else "MEANREV"
    risk = "NORMAL"

    # High-vol anywhere -> defensive
    if row.overlay_w == "HIGH_VOL" or row.overlay_d == "HIGH_VOL":
        style = "DEFENSIVE"
        risk = "REDUCED"

    # Daily contradiction -> reduced risk
    if row.base_d == "CHOP" and style == "TREND":
        risk = "REDUCED"
    if (row.base_d and str(row.base_d).startswith("TREND")) and style == "MEANREV":
        risk = "REDUCED"

    # Very choppy -> defensive (ER extremely low)
    if row.er20 is not None and not np.isnan(row.er20) and row.er20 < 0.15:
        # only flip if not strongly trending weekly
        if not (row.base_w and str(row.base_w).startswith("TREND")):
            style = "DEFENSIVE"
            risk = "REDUCED"

    return style, risk


def apply_costs(r: pd.Series, bps: float) -> pd.Series:
    """Apply round-trip costs in bps on days with non-zero exposure changes.

    For this MVP we approximate: if return series is non-zero, assume we traded.
    """
    if bps <= 0:
        return r
    cost = bps / 10000.0
    traded = r != 0
    return r - cost * traded.astype(float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="TSLA")
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--cost_bps", type=float, default=2.0, help="Approx per-day cost when active (bps)")
    args = ap.parse_args()

    end = pd.Timestamp.now().normalize()
    start = end - pd.DateOffset(months=max(args.months + 12, 18))

    px = yf.download(args.symbol, start=str(start.date()), end=str(end.date()), auto_adjust=True, progress=False)
    close = px["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()

    reg = compute_regimes(close)
    pb = playbook_returns(close)
    df = reg.join(pb, how="inner")

    cut = end - pd.DateOffset(months=args.months)
    df = df[df.index >= cut].copy()

    # selector decisions
    sel = df.apply(lambda r: select_style(r), axis=1, result_type="expand")
    df["style"] = sel[0]
    df["risk"] = sel[1]

    # map style to returns
    df["r_selector_raw"] = 0.0
    df.loc[df.style == "TREND", "r_selector_raw"] = df.loc[df.style == "TREND", "r_trend"]
    df.loc[df.style == "MEANREV", "r_selector_raw"] = df.loc[df.style == "MEANREV", "r_meanrev"]
    df.loc[df.style == "DEFENSIVE", "r_selector_raw"] = df.loc[df.style == "DEFENSIVE", "r_defensive"]

    # risk throttle: REDUCED halves exposure
    df["r_selector_raw"] = np.where(df.risk == "REDUCED", 0.5 * df["r_selector_raw"], df["r_selector_raw"])

    # apply costs
    df["r_selector"] = apply_costs(df["r_selector_raw"], args.cost_bps)
    df["r_trend_c"] = apply_costs(df["r_trend"], args.cost_bps)
    df["r_meanrev_c"] = apply_costs(df["r_meanrev"], args.cost_bps)

    # oracle (best ex-post of the three)
    r_stack = pd.concat([df["r_trend_c"], df["r_meanrev_c"], df["r_defensive"]], axis=1)
    df["r_oracle"] = r_stack.max(axis=1)

    # Summary
    print(f"Window: {cut.date()} → {end.date()}  symbol={args.symbol}  cost_bps={args.cost_bps}")
    for name, col in [
        ("selector", "r_selector"),
        ("trend", "r_trend_c"),
        ("meanrev", "r_meanrev_c"),
        ("defensive", "r_defensive"),
        ("buy_hold", "ret_next"),
        ("oracle", "r_oracle"),
    ]:
        m = metrics(df[col])
        print(f"- {name:9s} days={m.days:3d} tot={m.total_return:+.1%} mdd={m.max_drawdown:+.1%} sharpe~={m.sharpe_like:5.2f} mean={m.mean_daily:+.4%}")

    # Distribution of selected styles
    style_counts = df["style"].value_counts(dropna=False)
    risk_counts = df["risk"].value_counts(dropna=False)
    print("\nSelector mix:")
    print("styles:")
    print(style_counts.to_string())
    print("\nrisks:")
    print(risk_counts.to_string())

    # By weekly base regime
    print("\nSelector performance by WEEKLY base regime:")
    grp = df.dropna(subset=["base_w"]).groupby("base_w")["r_selector"].apply(lambda s: metrics(s))
    rows = []
    for k, m in grp.items():
        rows.append({"base_w": k, "days": m.days, "tot": m.total_return, "mdd": m.max_drawdown, "sharpe~": m.sharpe_like})
    if rows:
        print(pd.DataFrame(rows).sort_values("days", ascending=False).to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
