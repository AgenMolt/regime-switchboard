# Regime Switchboard — TSLA

**As of:** 2026-03-06 19:33 EST

## Labels
- **WEEKLY:** `TREND_UP+LOW_VOL` (confidence 90/100)
- **DAILY:** `CHOP+HIGH_VOL` (confidence 60/100)
- **STYLE:** **DEFENSIVE**
- **RISK:** **REDUCED**
- **MODE:** `STYLE=DEFENSIVE RISK=REDUCED`

## Key readings
- TSLA close: **396.73**
- TSLA vs 200D SMA: +4.63 (SMA200 392.10)
- Efficiency (20D): 0.00 (higher = trendier)
- Vol shock (RV20/RV60): 0.88
- VIX: 29.5

## Notes
- Weekly: Low-vol overlay
- Weekly: Directional tape → momentum/breakout styles tend to behave better
- Daily: High-vol overlay (VIX high or realized-vol shock)
- Daily: Low trend efficiency → mean-reversion / tighter targets tend to behave better
- Daily: High vol → size down, widen stops, fewer trades

## Playbook (bot-agnostic)
- Risk: size down, widen stops, avoid overtrading

(MVP v0 — simple rules; next step is to validate via walk-forward tests.)