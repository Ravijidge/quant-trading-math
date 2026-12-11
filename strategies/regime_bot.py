"""SPY regime-filter trading bot for IBKR (no LLM involved).

Strategy (qtmath Level 10): fit a 2-state Gaussian HMM to 5 years of SPY daily
log returns, filter forward, and hold SPY while P(calm state) > 0.5, else cash.

Talks to IB Gateway / TWS through the TWS API (ib_async). Refuses to run unless
every account on the connection is a paper account (ID starts with "DU").

Run once a day after the US close, e.g.
    python strategies/regime_bot.py              # dry run: prints what it would do
    python strategies/regime_bot.py --trade      # places the paper order
Orders are market-on-open (tif OPG), so they fill at the next session's open.

Requires: pip install ib_async  (and this repo: pip install -e .)
IB Gateway: log in with your PAPER username; Configure > Settings > API >
"Enable ActiveX and Socket Clients"; port 4002 (Gateway paper) or 7497 (TWS paper).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np
from qtmath import level10_research_ml as R

SYMBOL = "SPY"
ALLOCATION = 0.50          # fraction of net liquidation to hold when IN
THRESHOLD = 0.5            # P(calm) above this -> IN
sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402

LOG = paths.record("regime_bot_log.csv")


def regime_signal(closes) -> tuple[float, np.ndarray]:
    """Return (p_calm today, last 5 p_calm values). Uses only data up to today."""
    r = np.diff(np.log(np.asarray(closes, dtype=float)))
    P, mu, sd, _ = R.fit_gaussian_hmm(r, 2)
    p = R.hmm_filter(r, P, mu, sd)[:, 1]   # state 1 = higher-mean (calm) state
    return float(p[-1]), p[-5:]


def target_shares(net_liq: float, price: float, p_calm: float) -> int:
    return math.floor(ALLOCATION * net_liq / price) if p_calm > THRESHOLD else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4002, help="4002 Gateway paper, 7497 TWS paper")
    ap.add_argument("--client-id", type=int, default=17)
    ap.add_argument("--trade", action="store_true", help="actually place the order (default: dry run)")
    args = ap.parse_args()

    from ib_async import IB, Stock, Order  # imported here so the signal code is testable without it

    ib = IB()
    ib.connect(args.host, args.port, clientId=args.client_id, timeout=20)
    try:
        accounts = ib.managedAccounts()
        if not accounts or not all(a.startswith("DU") for a in accounts):
            print(f"REFUSING: connected accounts {accounts} are not all paper (DU...). Log in to Gateway with your paper username.")
            return 2
        acct = accounts[0]

        spy = Stock(SYMBOL, "SMART", "USD")
        ib.qualifyContracts(spy)
        bars = ib.reqHistoricalData(spy, endDateTime="", durationStr="5 Y", barSizeSetting="1 day",
                                    whatToShow="TRADES", useRTH=True, formatDate=1)
        if len(bars) < 500:
            print(f"Only {len(bars)} bars returned; not enough history. Aborting.")
            return 3
        closes = [b.close for b in bars]
        last_date, last_close = bars[-1].date, closes[-1]

        p_calm, recent = regime_signal(closes)
        net_liq = next(float(v.value) for v in ib.accountSummary(acct)
                       if v.tag == "NetLiquidation" and v.currency == "USD")
        held = int(sum(p.position for p in ib.positions(acct) if p.contract.symbol == SYMBOL))
        pending = [t for t in ib.openTrades() if t.contract.symbol == SYMBOL]

        target = target_shares(net_liq, last_close, p_calm)
        delta = target - held
        signal = "IN" if p_calm > THRESHOLD else "OUT"
        print(f"{last_date} {SYMBOL} {last_close:.2f} | p_calm {p_calm:.3f} (last 5: {np.round(recent, 3).tolist()}) -> {signal}")
        print(f"account {acct} net liq ${net_liq:,.0f} | holding {held} | target {target} | change {delta:+d}")

        action = "none"
        if delta == 0:
            print("No trade needed.")
        elif pending:
            print(f"{len(pending)} {SYMBOL} order(s) already pending; not adding another.")
            action = "skipped (pending)"
        # only trade on a regime flip (in<->out), not to chase small sizing drift
        elif (held == 0) == (target == 0):
            print("Regime unchanged; ignoring sizing drift.")
        else:
            side = "BUY" if delta > 0 else "SELL"
            order = Order(action=side, totalQuantity=abs(delta), orderType="MKT", tif="OPG", account=acct)
            if args.trade:
                t = ib.placeOrder(spy, order)
                ib.sleep(2)
                print(f"PLACED {side} {abs(delta)} {SYMBOL} market-on-open: status {t.orderStatus.status}")
                action = f"placed {side} {abs(delta)}"
            else:
                print(f"DRY RUN: would place {side} {abs(delta)} {SYMBOL} market-on-open. Re-run with --trade.")
                action = f"dry-run {side} {abs(delta)}"

        new = not LOG.exists()
        with LOG.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run_at", "bar_date", "close", "p_calm", "signal", "net_liq", "held", "target", "action"])
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), last_date, last_close,
                        round(p_calm, 4), signal, round(net_liq, 2), held, target, action])
        return 0
    finally:
        ib.disconnect()


if __name__ == "__main__":
    sys.exit(main())
