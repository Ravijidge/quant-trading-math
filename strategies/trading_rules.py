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


# --- real-time data check ---------------------------------------------------------------------------
# New trades are only opened on real-time prices. IBKR quietly falls back to 15-minute-delayed prices
# when the account has no real-time subscription for a stock (Warning 10167), when another session
# holds the live data (10197), or when the market is closed (frozen). Stops judged on delayed prices
# fire up to 15 minutes late, so entries need live data.
DELAYED_CODES = {354, 10089, 10090, 10167, 10168, 10197}
LIVE_TYPE = 1        # IBKR market data types: 1 live, 2 frozen, 3 delayed, 4 delayed frozen


def live_quote(ib, contract):
    """One snapshot quote. Returns (price, is_live, why_not_live). Never raises on a bad quote."""
    seen = []

    def on_error(req_id, code, msg, c=None):
        if code in DELAYED_CODES and (c is None or getattr(c, "conId", None) in (None, 0, contract.conId)):
            seen.append(code)

    ib.errorEvent += on_error
    try:
        t = ib.reqTickers(contract)[0]
    finally:
        ib.errorEvent -= on_error
    px = t.marketPrice()
    if px != px:
        px = t.close
    px = float(px) if px == px and px is not None else None
    kind = getattr(t, "marketDataType", LIVE_TYPE)
    if seen:
        why = f"IBKR sends delayed prices (warning {seen[0]})"
    elif kind != LIVE_TYPE:
        why = {2: "frozen prices (market closed)", 3: "delayed prices", 4: "delayed frozen prices"}.get(kind, f"data type {kind}")
    elif not px or px <= 0:
        why = "no price"
    else:
        why = ""
    return px, not why, why


# --- positions closed outside the bot (by hand in TWS / the app / Client Portal) ----------------------
def outside_fill_price(ib, symbol: str, action: str, since=None, own_ref: str = ""):
    """Average price of today's fills for `symbol` on the `action` side ("BUY"/"SELL") that this bot did NOT
    place (orderRef differs), at or after `since`. (price, shares) or (None, 0). Never raises."""
    side = {"BUY": "BOT", "SELL": "SLD"}[action]
    try:
        fills = ib.reqExecutions()
    except Exception:
        return None, 0
    shares = value = 0.0
    for f in fills or []:
        e = f.execution
        if f.contract.symbol != symbol or e.side != side or (own_ref and getattr(e, "orderRef", "") == own_ref):
            continue
        when = getattr(f, "time", None) or getattr(e, "time", None)
        if since is not None and when is not None and when < since:
            continue
        shares += float(e.shares)
        value += float(e.shares) * float(e.price)
    return (value / shares, int(shares)) if shares else (None, 0)
