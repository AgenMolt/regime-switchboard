#!/usr/bin/env python3
"""Post the TSLA regime switchboard card to Discord.

Used by cron (agentTurn) to publish into #regime-switchboard.
"""

import subprocess
import sys

CHANNEL_ID = "1480005515567169546"  # #regime-switchboard


def main() -> int:
    # Generate markdown
    p = subprocess.run([
        sys.executable,
        "regime_switchboard.py",
        "--symbol",
        "TSLA",
        "--outdir",
        "out",
    ], capture_output=True, text=True)

    if p.returncode != 0:
        text = "Switchboard run failed:\n" + (p.stderr[-1500:] if p.stderr else "(no stderr)")
    else:
        text = p.stdout

    # Use openclaw tool routing by printing a sentinel JSON to stdout is not available here;
    # this script is intended to be run by an agentTurn that will send `text`.
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
