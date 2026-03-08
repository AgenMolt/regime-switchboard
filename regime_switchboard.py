#!/usr/bin/env python3
"""Regime Switchboard (TSLA-focused)

MVP goal:
- Compute WEEKLY regime (slow / primary bias)
- Compute DAILY regime (fast / permission slip)
- Emit machine-readable JSON + human-readable Markdown

Data source: yfinance (no keys).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


# -------------------------
# Helpers
# -------------------------

def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _logret(close: pd.Series) -> pd.Series:
    return np.log(close).diff()


def _realized_vol(close: pd.Series, n: int) -> pd.Series:
    # annualized realized vol assuming 252 trading days
    r = _logret(close)
    return r.rolling(n, min_periods=n).std() * np.sqrt(252)


def _efficiency_ratio(close: pd.Series, n: int) -> pd.Series:
    """Kaufman's Efficiency Ratio.

    ER = |close_t - close_{t-n}| / sum_{i=1..n} |close_i - close_{i-1}|
    Range: [0, 1]. High = directional/trending; Low = choppy.
    """
    change = close.diff(n).abs()
    volatility = close.diff().abs().rolling(n, min_periods=n).sum()
    return (change / volatility).clip(0, 1)


@dataclass
class RegimeResult:
    symbol: str
    asof: str
    regime_weekly: str
    confidence_weekly: int
    regime_daily: str
    confidence_daily: int
    style: str  # TREND | MEANREV | DEFENSIVE
    risk: str   # NORMAL | REDUCED | OFF
    mode: str   # human-friendly summary
    notes: list[str]
    features: dict


# -------------------------
# Regime logic (simple + debuggable)
# -------------------------

def _label_from_features(*, trend: int, er: float, vol_shock: float, high_vol_flag: bool) -> tuple[str, int, list[str]]:
    notes: list[str] = []

    # Base label from trend/chop
    if trend > 0 and er >= 0.45:
        base = "TREND_UP"
    elif trend < 0 and er >= 0.45:
        base = "TREND_DOWN"
    else:
        base = "CHOP"

    # Overlay: volatility regime
    if high_vol_flag or (vol_shock is not None and vol_shock >= 1.35):
        overlay = "HIGH_VOL"
        notes.append("High-vol overlay (VIX high or realized-vol shock)")
    elif vol_shock is not None and vol_shock <= 0.85:
        overlay = "LOW_VOL"
        notes.append("Low-vol overlay")
    else:
        overlay = "NORMAL_VOL"

    # Compose label
    label = base if overlay == "NORMAL_VOL" else f"{base}+{overlay}"

    # Confidence (very rough, but consistent)
    conf = 50
    conf += 20 if er >= 0.55 else (10 if er >= 0.45 else -10)
    conf += 10 if abs(trend) == 1 else 0
    conf += 10 if overlay in ("HIGH_VOL", "LOW_VOL") else 0
    conf = int(max(5, min(95, conf)))

    # Add some interpretive notes
    if base == "CHOP":
        notes.append("Low trend efficiency → mean-reversion / tighter targets tend to behave better")
    else:
        notes.append("Directional tape → momentum/breakout styles tend to behave better")

    if overlay == "HIGH_VOL":
        notes.append("High vol → size down, widen stops, fewer trades")

    return label, conf, notes


def compute_switchboard(
    *,
    symbol: str = "TSLA",
    lookback_years: int = 10,
    # DEFAULT v1 params (documented in SWITCHBOARD_DEFAULTS.md)
    k: int = 25,
    cvar_q: float = 0.05,
    w_trend: float = 1.0,
    w_er: float = 4.0,
    w_volshock: float = 1.0,
    w_rv20: float = 1.0,
    defensive_hurdle: float = 0.002,
    reduced_z: float = 1.0,
    off_z: float = 2.5,
) -> RegimeResult:
    end = pd.Timestamp.utcnow().normalize()
    start = end - pd.DateOffset(years=lookback_years)

    # Download daily data
    px = yf.download([symbol, "SPY", "^VIX"], start=str(start.date()), end=str(end.date()), auto_adjust=True, progress=False)
    if px.empty:
        raise RuntimeError("No data returned from yfinance")

    close = px["Close"].copy()

    # Some tickers may be missing columns if yfinance hiccups
    for t in [symbol, "SPY"]:
        if t not in close.columns:
            raise RuntimeError(f"Missing Close for {t}")

    # DAILY features (TSLA-centric)
    tsla = close[symbol].dropna()
    sma200 = _sma(tsla, 200)
    sma50 = _sma(tsla, 50)
    slope50 = sma50.diff(20)  # ~1 month
    er20 = _efficiency_ratio(tsla, 20)
    rv20 = _realized_vol(tsla, 20)
    rv60 = _realized_vol(tsla, 60)
    vol_shock = (rv20 / rv60).replace([np.inf, -np.inf], np.nan)

    # VIX overlay (optional)
    vix = close.get("^VIX", pd.Series(dtype=float)).dropna()
    vix_level = float(vix.iloc[-1]) if len(vix) else None
    high_vol_flag = (vix_level is not None and vix_level >= 25)

    # Trend as sign of price vs sma200 (when available)
    trend_daily = 0
    if not np.isnan(sma200.iloc[-1]):
        trend_daily = 1 if tsla.iloc[-1] > sma200.iloc[-1] else -1

    daily_label, daily_conf, daily_notes = _label_from_features(
        trend=trend_daily,
        er=float(er20.iloc[-1]) if not np.isnan(er20.iloc[-1]) else 0.0,
        vol_shock=float(vol_shock.iloc[-1]) if not np.isnan(vol_shock.iloc[-1]) else None,
        high_vol_flag=high_vol_flag,
    )

    # WEEKLY features (resample TSLA)
    w = tsla.resample("W-FRI").last().dropna()
    sma20w = _sma(w, 20)
    sma50w = _sma(w, 50)
    slope20w = sma20w.diff(4)  # ~1 month
    er10w = _efficiency_ratio(w, 10)
    rv6w = _realized_vol(w, 6)  # vol on weekly logrets, still annualized-ish
    rv18w = _realized_vol(w, 18)
    vol_shock_w = (rv6w / rv18w).replace([np.inf, -np.inf], np.nan)

    trend_weekly = 0
    if len(sma50w) and not np.isnan(sma50w.iloc[-1]):
        trend_weekly = 1 if w.iloc[-1] > sma50w.iloc[-1] else -1

    weekly_high_vol_flag = False
    if not np.isnan(vol_shock_w.iloc[-1]):
        weekly_high_vol_flag = bool(vol_shock_w.iloc[-1] >= 1.25)

    weekly_label, weekly_conf, weekly_notes = _label_from_features(
        trend=trend_weekly,
        er=float(er10w.iloc[-1]) if not np.isnan(er10w.iloc[-1]) else 0.0,
        vol_shock=float(vol_shock_w.iloc[-1]) if not np.isnan(vol_shock_w.iloc[-1]) else None,
        high_vol_flag=weekly_high_vol_flag,
    )

    # -------------------------
    # Decision layer: STYLE + RISK (DEFAULT v1)
    # -------------------------
    # Use the walk-forward-selected logic (kNN over recent history) to pick STYLE.

    # Prepare daily feature z-scores using expanding stats (to avoid future leak)
    feat = pd.DataFrame(index=tsla.index)
    feat["trend"] = (tsla / sma200) - 1
    feat["er"] = er20
    feat["volshock"] = vol_shock
    feat["rv20"] = rv20

    z = pd.DataFrame(index=tsla.index)
    for c in feat.columns:
        mu = feat[c].expanding(min_periods=200).mean()
        sd = feat[c].expanding(min_periods=200).std().replace(0, np.nan)
        z[c] = (feat[c] - mu) / sd

    # Build neighbor set from last ~252 trading days
    train_days = 252
    tail_df = pd.DataFrame(index=tsla.index)
    tail_df["r_trend"] = (tsla.pct_change(20) > 0).astype(int) * tsla.pct_change().shift(-1)

    z5 = (tsla / _sma(tsla, 5)) - 1
    pos_mr = pd.Series(0, index=tsla.index)
    pos_mr[z5 < -0.02] = 1
    pos_mr[z5 > 0.02] = -1
    tail_df["r_meanrev"] = pos_mr * tsla.pct_change().shift(-1)
    tail_df["r_defensive"] = 0.0

    X = z[["trend", "er", "volshock", "rv20"]]
    weights = np.array([w_trend, w_er, w_volshock, w_rv20], dtype=float)

    def cvar(series: pd.Series, q: float) -> float:
        a = series.dropna().to_numpy(dtype=float)
        if len(a) < 30:
            return np.nan
        a = np.sort(a)
        kq = max(1, int(np.floor(len(a) * q)))
        return float(np.mean(a[:kq]))

    # If we don't have enough history, fall back to the old weekly/daily heuristic
    style = "DEFENSIVE"
    risk = "NORMAL"

    if len(tsla.dropna()) > 260:
        # take last available row
        i = len(X) - 2  # -2 because ret_next uses shift(-1)
        start_i = max(0, i - train_days)
        train_X = X.iloc[start_i:i]
        train_R = tail_df.iloc[start_i:i]

        x = X.iloc[i].to_numpy(dtype=float)
        feats = train_X.to_numpy(dtype=float)
        ok = np.isfinite(feats).all(axis=1) & np.isfinite(x).all()

        if ok.any():
            feats = feats[ok]
            train_R = train_R.iloc[np.where(ok)[0]]

            d = np.linalg.norm((feats - x) * weights, axis=1)
            idx = np.argsort(d)[:k]
            nn = train_R.iloc[idx]

            # lam derived from target DD (same heuristic)
            lam = 2.0 / max(0.15, 0.05)

            scores = {}
            for nm, col in {"TREND": "r_trend", "MEANREV": "r_meanrev", "DEFENSIVE": "r_defensive"}.items():
                r = nn[col]
                mu = float(r.mean())
                tail = cvar(r, cvar_q)
                risk_tail = float(max(0.0, -tail)) if not np.isnan(tail) else float(r.std())
                scores[nm] = mu - lam * risk_tail

            best_risky = max(scores["TREND"], scores["MEANREV"])
            if scores["DEFENSIVE"] < best_risky + defensive_hurdle:
                scores.pop("DEFENSIVE", None)

            style = max(scores.items(), key=lambda kv: kv[1])[0]

        # risk throttle from rv20 z-score
        rv20_z = float(X["rv20"].iloc[i]) if i < len(X) else np.nan
        if np.isfinite(rv20_z) and rv20_z >= off_z:
            style = "DEFENSIVE"
            risk = "OFF"
        elif np.isfinite(rv20_z) and rv20_z >= reduced_z:
            risk = "REDUCED"
        else:
            risk = "NORMAL"

    mode = f"STYLE={style} RISK={risk}"

    asof = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")

    # convenience: compute z-scores for "why" text using the last row we used for selection
    def _last_finite(s: pd.Series):
        s2 = s.dropna()
        return float(s2.iloc[-1]) if len(s2) else None

    why = {
        "trend_vs_sma200_pct": float((tsla.iloc[-1] / sma200.iloc[-1] - 1) * 100) if not np.isnan(sma200.iloc[-1]) else None,
        "er20": float(er20.iloc[-1]) if not np.isnan(er20.iloc[-1]) else None,
        "vol_shock": float(vol_shock.iloc[-1]) if not np.isnan(vol_shock.iloc[-1]) else None,
        "rv20": float(rv20.iloc[-1]) if not np.isnan(rv20.iloc[-1]) else None,
        "rv20_z": _last_finite(z["rv20"]),
        "er_z": _last_finite(z["er"]),
        "trend_z": _last_finite(z["trend"]),
        "volshock_z": _last_finite(z["volshock"]),
        "vix": vix_level,
    }

    features = {
        "daily": {
            "close": float(tsla.iloc[-1]),
            "sma200": float(sma200.iloc[-1]) if not np.isnan(sma200.iloc[-1]) else None,
            "slope50": float(slope50.iloc[-1]) if not np.isnan(slope50.iloc[-1]) else None,
            "er20": float(er20.iloc[-1]) if not np.isnan(er20.iloc[-1]) else None,
            "rv20": float(rv20.iloc[-1]) if not np.isnan(rv20.iloc[-1]) else None,
            "rv60": float(rv60.iloc[-1]) if not np.isnan(rv60.iloc[-1]) else None,
            "vol_shock": float(vol_shock.iloc[-1]) if not np.isnan(vol_shock.iloc[-1]) else None,
            "vix": vix_level,
            "why": why,
        },
        "weekly": {
            "close": float(w.iloc[-1]),
            "sma20w": float(sma20w.iloc[-1]) if not np.isnan(sma20w.iloc[-1]) else None,
            "sma50w": float(sma50w.iloc[-1]) if not np.isnan(sma50w.iloc[-1]) else None,
            "slope20w": float(slope20w.iloc[-1]) if not np.isnan(slope20w.iloc[-1]) else None,
            "er10w": float(er10w.iloc[-1]) if not np.isnan(er10w.iloc[-1]) else None,
            "vol_shock_w": float(vol_shock_w.iloc[-1]) if not np.isnan(vol_shock_w.iloc[-1]) else None,
        },
    }

    notes = []
    notes.extend([f"Weekly: {n}" for n in weekly_notes])
    notes.extend([f"Daily: {n}" for n in daily_notes])

    return RegimeResult(
        symbol=symbol,
        asof=asof,
        regime_weekly=weekly_label,
        confidence_weekly=weekly_conf,
        regime_daily=daily_label,
        confidence_daily=daily_conf,
        style=style,
        risk=risk,
        mode=mode,
        notes=notes,
        features=features,
    )


def render_markdown(r: RegimeResult) -> str:
    d = r.features["daily"]
    w = r.features["weekly"]

    lines: list[str] = []
    lines.append(f"# Regime Switchboard — {r.symbol}")
    lines.append("")
    lines.append(f"**As of:** {r.asof}")
    lines.append("")
    lines.append("## Labels")
    lines.append(f"- **WEEKLY:** `{r.regime_weekly}` (confidence {r.confidence_weekly}/100)")
    lines.append(f"- **DAILY:** `{r.regime_daily}` (confidence {r.confidence_daily}/100)")
    lines.append(f"- **STYLE:** **{r.style}**")
    lines.append(f"- **RISK:** **{r.risk}**")
    lines.append(f"- **MODE:** `{r.mode}`")
    lines.append("")
    lines.append("## Key readings")
    lines.append(f"- TSLA close: **{d['close']:.2f}**")
    if d.get("sma200"):
        lines.append(f"- TSLA vs 200D SMA: {d['close'] - d['sma200']:+.2f} (SMA200 {d['sma200']:.2f})")
    if d.get("er20") is not None:
        lines.append(f"- Efficiency (20D): {d['er20']:.2f} (higher = trendier)")
    if d.get("vol_shock") is not None:
        lines.append(f"- Vol shock (RV20/RV60): {d['vol_shock']:.2f}")
    if d.get("vix") is not None:
        lines.append(f"- VIX: {d['vix']:.1f}")

    # WHY (compact)
    why = (r.features.get("daily", {}) or {}).get("why", {}) or {}
    lines.append("")
    lines.append("## Why (drivers)")
    if why.get("er20") is not None:
        lines.append(f"- ER20: {why['er20']:.2f} (low=chop, high=trend)")
    if why.get("trend_vs_sma200_pct") is not None:
        lines.append(f"- Trend vs SMA200: {why['trend_vs_sma200_pct']:+.2f}%")
    if why.get("rv20_z") is not None:
        lines.append(f"- RV20 z-score: {why['rv20_z']:+.2f} (risk throttle)")
    if why.get("vol_shock") is not None:
        lines.append(f"- Vol shock (RV20/RV60): {why['vol_shock']:.2f}")
    if why.get("vix") is not None:
        lines.append(f"- VIX: {why['vix']:.1f}")

    lines.append("")
    lines.append("## Notes")
    for n in r.notes[:8]:
        lines.append(f"- {n}")

    lines.append("")
    lines.append("## Playbook (bot-agnostic)")
    if "CHOP" in r.mode:
        lines.append("- Favor: mean reversion, tighter targets, fewer trades")
    elif "TREND_UP" in r.mode or "TREND_DOWN" in r.mode:
        lines.append("- Favor: momentum/breakouts, let winners run")
    if "DEFENSIVE" in r.mode or "HIGH_VOL" in r.regime_daily or "HIGH_VOL" in r.regime_weekly:
        lines.append("- Risk: size down, widen stops, avoid overtrading")

    lines.append("")
    lines.append("(Switchboard DEFAULT v1 — walk-forward-tuned style selector.)")

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="TSLA")
    ap.add_argument("--outdir", default="out")
    args = ap.parse_args()

    r = compute_switchboard(symbol=args.symbol)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    (outdir / "regime.json").write_text(json.dumps(asdict(r), indent=2), encoding="utf-8")
    (outdir / "regime.md").write_text(render_markdown(r), encoding="utf-8")

    print(render_markdown(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
