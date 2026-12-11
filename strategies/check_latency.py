"""Measure how fast IBKR answers, from this computer through IB Gateway. Read-only: places no orders.

    python strategies\\check_latency.py            # 10 rounds of each test
    python strategies\\check_latency.py --rounds 30

Tests (milliseconds, median / worst):
  server time  - reqCurrentTime: this computer -> IB Gateway -> IBKR server -> back. Closest to a "ping".
  quote        - one snapshot quote for SPY (market data farm).
  bars         - 1 day of 1-minute bars for SPY (historical data farm; what the pattern trader asks every minute).
  contract     - contract details for SPY (security definition farm).
"""
import argparse
import statistics
import sys
import time

from ib_async import IB, Stock


def timed(fn, rounds):
    out = []
    for _ in range(rounds):
        t = time.perf_counter()
        try:
            fn()
        except Exception as e:
            print(f"    error: {e}")
            continue
        out.append(1000 * (time.perf_counter() - t))
    return out


def show(name, ms):
    if not ms:
        print(f"{name:12s}  no answers")
        return
    print(f"{name:12s}  median {statistics.median(ms):7.0f} ms   worst {max(ms):7.0f} ms   ({len(ms)} answers)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--port", type=int, default=4002)
    args = ap.parse_args()
    ib = IB()
    t = time.perf_counter()
    ib.connect("127.0.0.1", args.port, clientId=26, timeout=20, readonly=True)
    print(f"connect      {1000 * (time.perf_counter() - t):7.0f} ms  (accounts {ib.managedAccounts()})")
    spy = Stock("SPY", "SMART", "USD")
    ib.qualifyContracts(spy)
    ib.reqMarketDataType(3)
    show("server time", timed(ib.reqCurrentTime, args.rounds))
    show("quote", timed(lambda: ib.reqTickers(spy), min(args.rounds, 5)))
    show("bars", timed(lambda: ib.reqHistoricalData(spy, "", "1 D", "1 min", "TRADES", useRTH=False,
                                                    formatDate=2, timeout=30), min(args.rounds, 5)))
    show("contract", timed(lambda: ib.reqContractDetails(spy), min(args.rounds, 5)))
    ib.disconnect()
    print("\nRough guide from India: server time under ~300 ms is fine for these bots (they act once a minute).\n"
          "Bars taking several seconds, or timing out, means IBKR's historical data farm is slow, not your network.")


if __name__ == "__main__":
    sys.exit(main())
