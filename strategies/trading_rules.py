"""Rules shared by the news suggester and the pattern trader: the watchlist, market hours and position limits/exits.

Change a number here and both bots use it after a restart.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")

# ---- position size and limits
POSITION_PCT = 0.10                  # 10% of net liquidation per trade
MAX_OPEN = 3                         # at most this many open positions
STOP_PCT, TARGET_PCT = 0.02, 0.04    # exit at -2% (stop) or +4% (target)
MAX_HOLD_MIN = 120                   # exit after 2 hours at the latest
FLATTEN_BEFORE = dt.time(19, 50)     # the exchange pauses 20:00-21:00 ET; never hold through it (or the weekend)

# ---- watchlist: strategies/watchlist.txt, one ticker per line; this is only the fallback if it's missing or empty
DEFAULT_WATCHLIST = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA")
WATCHLIST_FILE = Path(__file__).parent / "watchlist.txt"


def load_watchlist(path: Path = None) -> tuple[str, ...]:
    """Tickers from watchlist.txt: one per line, '#' starts a comment, QQQ and duplicates dropped."""
    path = path or WATCHLIST_FILE
    syms = []
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            for x in re.split(r"[,\s]+", line.split("#", 1)[0].strip().upper()):
                if x and x != "QQQ" and x not in syms:
                    syms.append(x)
    return tuple(syms) or DEFAULT_WATCHLIST


def in_segments(hours: str, now: dt.datetime) -> bool:
    """IBKR tradingHours/liquidHours: '20261211:0400-20261211:2000;20261211:2100-20261212:0400;20261213:CLOSED'."""
    for part in (hours or "").split(";"):
        if "CLOSED" in part or "-" not in part:
            continue
        a, b = part.split("-")
        try:
            o = dt.datetime.strptime(a, "%Y%m%d:%H%M").replace(tzinfo=NY)
            c = dt.datetime.strptime(b, "%Y%m%d:%H%M").replace(tzinfo=NY)
        except ValueError:
            continue
        if o <= now < c:
            return True
    return False


def exit_reason(pos: dict, price: float, now: dt.datetime) -> str | None:
    """Why an open position should be closed now ('stop', 'target', 'time', 'session break'), or None."""
    move = pos["side"] * (price / pos["entry"] - 1)
    if move <= -STOP_PCT:
        return "stop"
    if move >= TARGET_PCT:
        return "target"
    if now - dt.datetime.fromisoformat(pos["opened"]) >= dt.timedelta(minutes=MAX_HOLD_MIN):
        return "time"
    if FLATTEN_BEFORE <= now.time() < dt.time(21, 0) or (now.weekday() == 4 and now.time() >= FLATTEN_BEFORE):
        return "session break"
    return None
