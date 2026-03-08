# Switchboard Defaults

## SWITCHBOARD_DEFAULT v1 (2026-03-07)

Selected via multi-window walk-forward constraint search.

**Goal:** regime switchboard for TSLA (STYLE/RISK), not an execution bot.

### Parameters
- kNN neighbors: `k=25`
- Tail risk proxy: `CVaR q=0.05`
- Feature weights: `w_trend=1, w_er=4, w_volshock=1, w_rv20=1`
- Volatility OFF threshold: `off_z=2.5` (RV20 z-score)
- Risk throttle: `reduced_z=1.0`
- Defensive hurdle: `0.002` (daily return units)
- Costs used in research: `2 bps` per active day

### Walk-forward results (TSLA)
- 12M: `+93.4%` total, `-7.0%` max DD
- 24M: `+47.0%` total, `-11.0%` max DD
- 36M: `+170.4%` total, `-25.0%` max DD

### Participation (24M)
- Active days (TREND+MEANREV): `137` / ~500
- Mix (24M): DEF 364 / MR 79 / TREND 58

### Notes
- This configuration is intentionally conservative; it is designed to reduce drawdowns and inform which specialized bot to run.
- Next planned improvements: add explainability (“why” text), tighten participation without violating DD budgets.
