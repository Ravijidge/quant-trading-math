"""Backtest VWAP mean reversion on your watchlist with 1-minute bars from IB Gateway.

Read-only: connects to the paper gateway with its own client ID (25) and never sends orders. Bars are saved
under strategies/data/bars/ so a rerun (or trying other settings) doesn't download them again.

    python strategies\\backtest_vwap_reversion.py                 # last 20 trading days, whole watchlist
    python strategies\\backtest_vwap_reversion.py --days 40 --z 2.5
    python strategies\\backtest_vwap_reversion.py --offline       # only bars already saved, no IBKR

It compares several stretch levels (z) so you can see whether the edge survives costs, and writes every
trade to strategies/records/backtest_vwap_reversion_trades.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402
import vwap_reversion as V  # noqa: E402
from trading_rules import load_watchlist  # noqa: E402

NY = ZoneInfo("America/New_York")
BARS_DIR = Path(__file__).parent / "data" / "bars"
OUT = paths.record("backtest_vwap_reversion_trades.csv")


def cache_file(sym, day):
    return BARS_DIR / sym / f"{day.isoformat()}.csv"


def load_cached(sym, day):
    f = cache_file(sym, day)
    if not f.exists():
        return None
    with f.open() as fh:
        return [(dt.datetime.fromisoformat(r["time"]), float(r["high"]), float(r["low"]), float(r["close"]),
                 float(r["volume"])) for r in csv.DictReader(fh)]


def save_cached(sym, day, bars):
    f = cache_file(sym, day)
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "high", "low", "close", "volume"])
        for b in bars:
            w.writerow([b[0].isoformat(), b[1], b[2], b[3], b[4]])


def trading_days(n):
    """The last n weekdays before today (holidays simply come back empty)."""
    out, d = [], dt.datetime.now(NY).date()
    while len(out) < n:
        d -= dt.timedelta(days=1)
        if d.weekday() < 5:
            out.append(d)
    return sorted(out)


def download(ib, sym, day):
    from ib_async import Stock
    c = Stock(sym, "SMART", "USD")
    if not ib.qualifyContracts(c):
        return []
    end = dt.datetime.combine(day, dt.time(16, 0), NY).astimezone(dt.timezone.utc).strftime("%Y%m%d-%H:%M:%S")
    data = ib.reqHistoricalData(c, end, "1 D", "1 min", "TRADES", useRTH=True, formatDate=2, timeout=30) or []
    return [(b.date.astimezone(NY), float(b.high), float(b.low), float(b.close), float(b.volume)) for b in data]


def stats(trades):
    if not trades:
        return "no trades"
    r = [t["ret"] for t in trades]
    wins = sum(x > 0 for x in r)
    avg = sum(r) / len(r)
    total = 1.0
    for x in r:
        total *= 1 + x * 0.10                                 # each trade uses 10% of the account
    return (f"{len(r):4d} trades | win {100 * wins / len(r):4.0f}% | avg {100 * avg:+.3f}% per trade | "
            f"account {100 * (total - 1):+.2f}% (10% per trade)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--z", type=float, default=None, help="test only this stretch level")
    ap.add_argument("--cost", type=float, default=0.0002, help="per side, as a fraction (0.0002 = 0.02%%)")
    ap.add_argument("--symbols", nargs="*", help="default: watchlist.txt")
    ap.add_argument("--port", type=int, default=4002)
    ap.add_argument("--offline", action="store_true", help="use only saved bars, don't connect")
    args = ap.parse_args()

    syms = args.symbols or load_watchlist()
    days = trading_days(args.days)
    ib = None
    if not args.offline:
        from ib_async import IB
        ib = IB()
        ib.connect("127.0.0.1", args.port, clientId=25, timeout=20, readonly=True)
        accts = ib.managedAccounts()
        if not accts or not all(a.startswith("DU") for a in accts):
            ib.disconnect()
            sys.exit(f"REFUSING: {accts} is not a paper account.")

    data = {}
    for sym in syms:
        for day in days:
            bars = load_cached(sym, day)
            if bars is None and ib is not None:
                try:
                    bars = download(ib, sym, day)
                except Exception as e:
                    print(f"  {sym} {day}: {e}")
                    bars = []
                if bars:
                    save_cached(sym, day, bars)
                time.sleep(0.5)                                # stay well inside IBKR's request pacing
            if bars:
                data[(sym, day)] = bars
        print(f"{sym}: {sum(1 for k in data if k[0] == sym)} days of 1-min bars")
    if ib is not None:
        ib.disconnect()
    if not data:
        sys.exit("No bars. Is IB Gateway running on port %d?" % args.port)

    levels = [args.z] if args.z else [1.5, 2.0, 2.5, 3.0]
    print(f"\nVWAP mean reversion, {len(syms)} stocks, {len(days)} days, cost {100 * args.cost:.3f}% per side\n")
    all_trades = []
    for z in levels:
        trades = []
        for (sym, day), bars in sorted(data.items()):
            for t in V.simulate_day(bars, cost=args.cost, z_entry=z):
                trades.append({"z": z, "symbol": sym, "day": day.isoformat(), **t})
        print(f"z >= {z}: {stats(trades)}")
        for why in ("vwap target", "stop", "time", "end of day"):
            sub = [t for t in trades if t["reason"] == why]
            if sub:
                print(f"     {why:12s} {len(sub):4d}  avg {100 * sum(t['ret'] for t in sub) / len(sub):+.3f}%")
        all_trades += trades

    main_z = args.z or V.Z_ENTRY
    by_sym = {}
    for t in all_trades:
        if t["z"] == main_z:
            by_sym.setdefault(t["symbol"], []).append(t)
    print(f"\nPer stock at z >= {main_z} (the live bot's setting):")
    for sym, ts in sorted(by_sym.items(), key=lambda kv: -sum(t["ret"] for t in kv[1])):
        print(f"  {sym:6s} {stats(ts)}")

    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["z", "symbol", "day", "side", "entry", "exit", "reason", "ret",
                                           "opened", "closed"])
        w.writeheader()
        for t in all_trades:
            w.writerow({**t, "opened": t["opened"].isoformat(), "closed": t["closed"].isoformat()})
    print(f"\nEvery trade: {OUT}")
    print("Judge it by 'avg per trade' after costs and by the number of trades. A small positive average on a "
          "few dozen trades is not proof; on hundreds it starts to mean something.")


if __name__ == "__main__":
    main()
