"""RSI-2 mean-reversion trading bot for IBKR (no LLM involved).

Strategy (Connors RSI-2), signal computed on SPY daily closes:
  ENTER when not holding, 2-day RSI < 10 and SPY close > its 200-day average (a dip in an uptrend).
  EXIT  when holding and SPY close > its 5-day average (the bounce).

Trades VOO (also tracks the S&P 500) so it never mixes positions with regime_bot.py, which trades SPY.
Orders are market-on-open (tif OPG): signal at today's close, fill at the next open.
Refuses to run unless every account on the connection is a paper account (ID starts with "DU").

    python strategies/rsi2_bot.py            # dry run: prints what it would do
    python strategies/rsi2_bot.py --trade    # places the paper order

Requires: pip install ib_async (and this repo: pip install -e .). IB Gateway logged in with
your PAPER username, API port 4002, "Read-Only API" unticked for --trade.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np

SIGNAL_SYMBOL = "SPY"      # prices the signal is computed on
TRADE_SYMBOL = "VOO"       # instrument actually traded
ALLOCATION = 0.50          # fraction of net liquidation to hold when IN
RSI_ENTRY = 10.0
sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402

LOG = paths.record("rsi2_bot_log.csv")


def sma(x: np.ndarray, n: int) -> float:
    return float(np.mean(x[-n:]))


def rsi(x: np.ndarray, n: int = 2) -> float:
    """Wilder RSI of the last bar (same calculation as backtest_more.py)."""
    d = np.diff(x, prepend=x[0])
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    a_up = a_dn = 0.0
    for u, w in zip(up[1:], dn[1:]):
        a_up = (a_up * (n - 1) + u) / n
        a_dn = (a_dn * (n - 1) + w) / n
    return float(100 - 100 / (1 + a_up / max(a_dn, 1e-12)))


def decide(closes, holding: bool) -> tuple[str, dict]:
    """Return ("BUY" | "SELL" | "HOLD", indicators). Uses only data up to the last close."""
    c = np.asarray(closes, dtype=float)
    ind = {"close": c[-1], "rsi2": rsi(c), "sma200": sma(c, 200), "sma5": sma(c, 5)}
    if not holding and ind["rsi2"] < RSI_ENTRY and ind["close"] > ind["sma200"]:
        return "BUY", ind
    if holding and ind["close"] > ind["sma5"]:
        return "SELL", ind
    return "HOLD", ind


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4002, help="4002 Gateway paper, 7497 TWS paper")
    ap.add_argument("--client-id", type=int, default=18)  # different from regime_bot (17)
    ap.add_argument("--trade", action="store_true", help="actually place the order (default: dry run)")
    args = ap.parse_args()

    from ib_async import IB, Stock, Order

    ib = IB()
    ib.connect(args.host, args.port, clientId=args.client_id, timeout=20)
    try:
        accounts = ib.managedAccounts()
        if not accounts or not all(a.startswith("DU") for a in accounts):
            print(f"REFUSING: connected accounts {accounts} are not all paper (DU...). Log in to Gateway with your paper username.")
            return 2
        acct = accounts[0]

        sig_c, trd_c = Stock(SIGNAL_SYMBOL, "SMART", "USD"), Stock(TRADE_SYMBOL, "SMART", "USD")
        ib.qualifyContracts(sig_c, trd_c)
        bars = ib.reqHistoricalData(sig_c, endDateTime="", durationStr="2 Y", barSizeSetting="1 day",
                                    whatToShow="TRADES", useRTH=True, formatDate=1)
        if len(bars) < 250:
            print(f"Only {len(bars)} {SIGNAL_SYMBOL} bars returned; need 250+. Aborting.")
            return 3
        tbars = ib.reqHistoricalData(trd_c, endDateTime="", durationStr="5 D", barSizeSetting="1 day",
                                     whatToShow="TRADES", useRTH=True, formatDate=1)
        if not tbars:
            print(f"No {TRADE_SYMBOL} price returned. Aborting.")
            return 3
        trade_px = tbars[-1].close

        held = int(sum(p.position for p in ib.positions(acct) if p.contract.symbol == TRADE_SYMBOL))
        net_liq = next(float(v.value) for v in ib.accountSummary(acct)
                       if v.tag == "NetLiquidation" and v.currency == "USD")
        pending = [t for t in ib.openTrades() if t.contract.symbol == TRADE_SYMBOL]

        decision, ind = decide([b.close for b in bars], holding=held > 0)
        print(f"{bars[-1].date} {SIGNAL_SYMBOL} {ind['close']:.2f} | RSI-2 {ind['rsi2']:.1f} | "
              f"200d avg {ind['sma200']:.2f} | 5d avg {ind['sma5']:.2f} -> {decision}")
        print(f"account {acct} net liq ${net_liq:,.0f} | holding {held} {TRADE_SYMBOL} @ {trade_px:.2f}")

        action, qty = "none", 0
        if decision == "BUY":
            qty = math.floor(ALLOCATION * net_liq / trade_px)
        elif decision == "SELL":
            qty = held
        if decision == "HOLD" or qty <= 0:
            print("No trade needed.")
        elif pending:
            print(f"{len(pending)} {TRADE_SYMBOL} order(s) already pending; not adding another.")
            action = "skipped (pending)"
        else:
            order = Order(action=decision, totalQuantity=qty, orderType="MKT", tif="OPG",
                          account=acct, orderRef="rsi2_bot")
            if args.trade:
                t = ib.placeOrder(trd_c, order)
                ib.sleep(2)
                print(f"PLACED {decision} {qty} {TRADE_SYMBOL} market-on-open: status {t.orderStatus.status}")
                action = f"placed {decision} {qty}"
            else:
                print(f"DRY RUN: would place {decision} {qty} {TRADE_SYMBOL} market-on-open. Re-run with --trade.")
                action = f"dry-run {decision} {qty}"

        new = not LOG.exists()
        with LOG.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run_at", "bar_date", "spy_close", "rsi2", "sma200", "sma5", "decision",
                            "net_liq", "held", "action"])
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), bars[-1].date, ind["close"],
                        round(ind["rsi2"], 2), round(ind["sma200"], 2), round(ind["sma5"], 2), decision,
                        round(net_liq, 2), held, action])
        return 0
    finally:
        ib.disconnect()


if __name__ == "__main__":
    sys.exit(main())
