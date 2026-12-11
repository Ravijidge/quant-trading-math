"""Intraday / round-the-clock strategy backtests on QQQ.

Data: IBKR hourly bars incl. extended hours (Feb-Dec 2026) and daily bars (5 years).
All times converted to New York time. Costs per side: 2 bp in the regular session, 5 bp outside it.

  A. Intraday momentum: sign of (prev 16:00 close -> 10:00 price) decides long/short for the last hour 15:00-16:00.
  B. Opening-hour breakout: break of the 09:00-10:00 bar's range on an hourly close -> enter, exit 16:00, stop at the other side.
  C. Overnight drift: long QQQ from the 16:00 close to the next 09:30 open, flat during the day (daily data, 5y).
  D. Day-only (the mirror of C): long 09:30 open -> 16:00 close.

Usage: python strategies/backtest_intraday.py QQQ_1h_ext.txt QQQ_daily.json
"""
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import qtmath as qm

NY = ZoneInfo("America/New_York")
C_RTH, C_EXT = 0.0002, 0.0005


def read(path):
    raw = json.load(open(path))
    return json.loads(raw[0]["text"]) if isinstance(raw, list) else raw


def stats(name, r, per_year=252):
    r = np.asarray(r, float)
    eq = np.cumprod(1 + r)
    yrs = r.size / per_year
    sr = qm.sharpe_ratio(r) * np.sqrt(per_year) if r.std() > 0 else 0.0
    hit = np.mean(r[r != 0] > 0) if np.any(r != 0) else 0
    print(f"{name:34s} days {r.size:4d}  CAGR {eq[-1] ** (1 / yrs) - 1:7.1%}  Sharpe {sr:5.2f}  "
          f"MaxDD {qm.max_drawdown(eq):6.1%}  win {hit:4.0%}  total {eq[-1] - 1:+6.1%}")
    return r


def hourly_days(d):
    days = defaultdict(dict)
    for t, o, h, l, c in zip(d["time"], d["open"], d["high"], d["low"], d["close"]):
        ts = datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(NY)
        days[ts.date()][ts.hour] = (o, h, l, c)
    return dict(sorted(days.items()))


if __name__ == "__main__":
    hourly = hourly_days(read(sys.argv[1]))
    daily = read(sys.argv[2])
    out = {}

    # ---- A and B on hourly bars (regular-session days only, need bars 9..15)
    A, B, prev_close = [], [], None
    for day, bars in hourly.items():
        if not all(h in bars for h in range(9, 16)) or day.weekday() >= 5:
            prev_close = bars.get(15, (None,) * 4)[3] if 15 in bars else prev_close
            continue
        # IBKR hourly bars with extended hours start on the hour: bar 9 = 09:00-10:00, bar 15 = 15:00-16:00
        p10, last_o, last_c = bars[9][3], bars[15][0], bars[15][3]
        if prev_close:
            s = np.sign(p10 / prev_close - 1)
            A.append(s * (last_c / last_o - 1) - (2 * C_RTH if s else 0))
        else:
            A.append(0.0)
        hi, lo = bars[9][1], bars[9][2]
        pos, entry, ret = 0, None, 0.0
        for h in range(10, 16):
            o, hh, ll, c = bars[h]
            if pos == 0:
                if c > hi:
                    pos, entry = 1, c
                elif c < lo:
                    pos, entry = -1, c
            elif (pos == 1 and ll < lo) or (pos == -1 and hh > hi):   # stop at the other side of the range
                ret = pos * ((lo if pos == 1 else hi) / entry - 1) - 2 * C_RTH
                pos = 2  # done for the day
                break
        if pos in (1, -1):
            ret = pos * (bars[15][3] / entry - 1) - 2 * C_RTH
        B.append(ret)
        prev_close = last_c
    print(f"Hourly data: {len(A)} regular-session days, {min(hourly)} -> {max(hourly)}\n")
    out["A Intraday momentum (last hour)"] = stats("A Intraday momentum (last hour)", A)
    out["B Opening-hour breakout"] = stats("B Opening-hour breakout", B)
    qqq_days = [bars[15][3] / bars[9][0] - 1 for day, bars in hourly.items() if all(h in bars for h in range(9, 16))]
    stats("  QQQ 09:00-16:00 same days (ref)", qqq_days)

    # ---- C and D on daily bars (5 years)
    o, c = np.array(daily["open"]), np.array(daily["close"])
    night = o[1:] / c[:-1] - 1 - 2 * C_EXT
    day_ = c[1:] / o[1:] - 1 - 2 * C_RTH
    print(f"\nDaily data: {o.size} days, {daily['time'][0][:10]} -> {daily['time'][-1][:10]}\n")
    out["C Overnight drift (5y)"] = stats("C Overnight drift (5y)", night)
    out["D Day session only (5y)"] = stats("D Day session only (5y)", day_)
    stats("  QQQ buy & hold (5y, ref)", c[1:] / c[:-1] - 1)
    stats("C Overnight drift (last 12m)", night[-252:])
    stats("C Overnight drift, no cost (5y)", night + 2 * C_EXT)

    for k, v in out.items():
        np.savetxt(f"strategies/intraday_{k[0]}.csv", v, fmt="%.8f")
