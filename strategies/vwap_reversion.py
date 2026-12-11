"""VWAP mean reversion: the rules, shared by pattern_trader.py (--strategy reversion) and the backtest.

Idea: during regular hours a stock that has stretched unusually far from its session VWAP *without* news
and *without* a volume surge tends to drift back toward VWAP. Moves with news or heavy volume are usually
real (momentum), so those are not faded.

Entry (all must hold, regular hours only, 10:00-15:30 ET):
  * price is at least Z_ENTRY standard deviations and MIN_DEV away from the session VWAP
  * volume over the last 15 min is no more than MAX_REL_VOL x normal (a calm stretch, not a news spike)
  * the last 1-min bar turned back toward VWAP (stops the bot catching a falling knife on the way down)
  * (live bot only) no rated news headline about the stock in the last NEWS_QUIET_MIN minutes
Exit, whichever comes first:
  * target: price touches VWAP again
  * stop:   STOP_PCT against the entry
  * time:   MAX_HOLD_MIN after entry, and always by 15:55 ET (no overnight reversion trades)

Pure functions only (no IBKR), so they can be unit-tested and backtested on the same code.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

Z_ENTRY = 2.0                  # how stretched (in standard deviations of the distance from VWAP)
MIN_DEV = 0.004                # and at least 0.4% away from VWAP
MAX_REL_VOL = 2.0              # recent volume no more than 2x normal
LOOKBACK_MIN = 15
MIN_SESSION_BARS = 30          # VWAP needs 30 minutes to settle
STOP_PCT = 0.01                # 1% stop (the target is usually 0.4-1% away)
MAX_HOLD_MIN = 60
NEWS_QUIET_MIN = 60
RTH_OPEN = dt.time(9, 30)
FIRST_ENTRY = dt.time(10, 0)
LAST_ENTRY = dt.time(15, 30)
FLATTEN_AT = dt.time(15, 55)


def session_bars(bars, day: dt.date):
    """Regular-hours bars of `day` from 9:30 ET. bars: [(time, high, low, close, volume)] oldest first."""
    return [b for b in bars if b[0].date() == day and RTH_OPEN <= b[0].time() < dt.time(16, 0)]


def running_vwap(b):
    h, l, c, v = (np.array([x[i] for x in b], dtype=float) for i in (1, 2, 3, 4))
    tp = (h + l + c) / 3
    cv = np.cumsum(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        vw = np.where(cv > 0, np.cumsum(tp * v) / np.where(cv > 0, cv, 1), tp)
    return c, v, vw


def reversion_signal(bars, now: dt.datetime, z_entry: float = Z_ENTRY, min_dev: float = MIN_DEV,
                     max_rel_vol: float = MAX_REL_VOL):
    """Returns (action, details): action is "BUY", "SELL" or None. details always says why."""
    t = now.time()
    if not (FIRST_ENTRY <= t < LAST_ENTRY):
        return None, {"why": "outside 10:00-15:30 ET"}
    b = session_bars(bars, now.date())
    if len(b) < MIN_SESSION_BARS:
        return None, {"why": f"only {len(b)} regular-hours bars (need {MIN_SESSION_BARS})"}
    c, v, vw = running_vwap(b)
    if v.sum() <= 0:
        return None, {"why": "no volume"}
    dev = c / vw - 1
    sd = float(np.std(dev))
    last, vwap_now, d_now = float(c[-1]), float(vw[-1]), float(dev[-1])
    z = d_now / sd if sd > 0 else 0.0
    recent = v[-LOOKBACK_MIN:].mean()
    before = v[:-LOOKBACK_MIN].mean()              # session average before the last 15 minutes
    rel_vol = float(recent / before) if before > 0 else 0.0
    turned_up, turned_down = c[-1] > c[-2], c[-1] < c[-2]
    d = {"last": round(last, 4), "vwap": round(vwap_now, 4), "dev_pct": round(100 * d_now, 3),
         "z": round(z, 2), "rel_volume": round(rel_vol, 2)}
    action = "BUY" if d_now < 0 else "SELL"
    miss = []
    if abs(z) < z_entry:
        miss.append(f"only {abs(z):.1f} sd from VWAP (need {z_entry})")
    if abs(d_now) < min_dev:
        miss.append(f"only {100 * abs(d_now):.2f}% from VWAP (need {100 * min_dev:.1f}%)")
    if rel_vol > max_rel_vol:
        miss.append(f"volume {rel_vol:.1f}x > {max_rel_vol}x (looks like a real move)")
    if not (turned_up if action == "BUY" else turned_down):
        miss.append("not turning back toward VWAP yet")
    if miss:
        d["why"] = ", ".join(miss)
        return None, d
    return action, d


def reversion_exit(side: int, entry: float, opened: dt.datetime, price: float, vwap: float | None,
                   now: dt.datetime) -> str:
    """'' to keep holding, otherwise the exit reason. side: +1 long, -1 short."""
    if side * (price / entry - 1) <= -STOP_PCT:
        return "stop"
    if vwap is not None and side * (price - vwap) >= 0:
        return "vwap target"
    if now - opened >= dt.timedelta(minutes=MAX_HOLD_MIN):
        return "time"
    if now.time() >= FLATTEN_AT or now.date() != opened.date():
        return "end of day"
    return ""


def session_vwap(bars, day: dt.date):
    """Current regular-hours VWAP of `day`, or None."""
    b = session_bars(bars, day)
    if not b:
        return None
    _, v, vw = running_vwap(b)
    return float(vw[-1]) if v.sum() > 0 else None


def simulate_day(bars, cost: float = 0.0002, **kw):
    """Backtest one stock-day on 1-min bars, same rules as the live bot: at most one trade per stock per day,
    filled at the close of the bar after the signal. cost is per side (commission + slippage).
    Returns a list of trades: dict(side, entry, exit, reason, ret, opened, closed)."""
    if not bars:
        return []
    day = bars[-1][0].date()
    b = session_bars(bars, day)
    for i in range(MIN_SESSION_BARS, len(b) - 1):
        now = b[i][0] + dt.timedelta(minutes=1)           # bar i is finished
        act, _ = reversion_signal(b[:i + 1], now, **kw)
        if not act:
            continue
        side = 1 if act == "BUY" else -1
        entry, opened = b[i + 1][3], now + dt.timedelta(minutes=1)
        c, v, vw = running_vwap(b)
        for j in range(i + 2, len(b)):
            t = b[j][0] + dt.timedelta(minutes=1)
            hi, lo, cl = b[j][1], b[j][2], b[j][3]
            stop_px = entry * (1 - side * STOP_PCT)
            if (side > 0 and lo <= stop_px) or (side < 0 and hi >= stop_px):
                px, why = stop_px, "stop"
            elif (side > 0 and hi >= vw[j]) or (side < 0 and lo <= vw[j]):
                px, why = float(vw[j]), "vwap target"
            else:
                why = reversion_exit(side, entry, opened, cl, None, t)
                px = cl
            if why:
                ret = side * (px / entry - 1) - 2 * cost
                return [{"side": side, "entry": entry, "exit": px, "reason": why, "ret": ret,
                         "opened": opened, "closed": t}]
        cl = b[-1][3]
        return [{"side": side, "entry": entry, "exit": cl, "reason": "end of data",
                 "ret": side * (cl / entry - 1) - 2 * cost, "opened": opened, "closed": b[-1][0]}]
    return []
