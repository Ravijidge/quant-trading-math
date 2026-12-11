"""Always-on intraday momentum bot for QQQ on IBKR (paper experiment, no LLM involved).

Strategy "A" from backtest_intraday.py, every regular US trading day (New York time):
  10:00  signal = sign(QQQ price at 10:00 / previous day's 16:00 close - 1)
  15:00  enter in that direction (long if up, short if down) with a market order
         and immediately queue a market-on-close (MOC) order to exit at the 16:00 close
  15:00-15:49  safety stop: if the trade loses more than MAX_LOSS of net liquidation,
         cancel the MOC and exit at market
  16:05  check the position is flat and log the day

Backtest (Feb-Dec 2026, hourly data, costs incl.): +0.2%/yr, Sharpe 0.07 -> break-even, NO proven edge.
This is a learning experiment: see how live fills and slippage compare with the backtest.

Startup: checks IBKR first. A QQQ position whose 16:00 close order is still pending is resumed (safety stop
restarts, close order kept); a QQQ position without one is sold in regular hours; its own leftover orders are
cancelled (a pending close order with no position too); other positions and orders are left alone and logged.

Safety: refuses to run unless every account is a paper account (ID starts with "DU"); trades only QQQ
(the other bots use SPY / VOO); skips half-days, holidays and days it starts too late; reconnects if
IB Gateway restarts. Default is DRY RUN: it logs what it would do and the hypothetical P&L.

    python strategies/intraday_momentum_bot.py                # dry run, runs forever
    python strategies/intraday_momentum_bot.py --trade        # paper trading, runs forever
    python strategies/intraday_momentum_bot.py --long-only    # never short (flat on down mornings)
    python strategies/intraday_momentum_bot.py --trade --news-filter   # + LLM news filter (news_filter.py)
Stop it with Ctrl+C.

Requires: pip install ib_async (and this repo). IB Gateway logged in with your PAPER username,
API port 4002, "Read-Only API" unticked for --trade.
"""
from __future__ import annotations

import argparse
import csv
import json
import datetime as dt
import logging
import math
import os
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent))
import news_filter  # noqa: E402
import paths  # noqa: E402
from trading_rules import live_quote, outside_fill_price  # noqa: E402

NY = ZoneInfo("America/New_York")
SYMBOL = "QQQ"
ALLOCATION = 0.50        # fraction of net liquidation per trade
MAX_LOSS = 0.01          # safety stop: exit if the open trade loses > 1% of net liquidation
SIGNAL_T = dt.time(10, 0)
ENTRY_T = dt.time(15, 0)
NEWS_T = dt.time(14, 50)        # LLM news check (only with --news-filter)
MOC_CUTOFF_T = dt.time(15, 49)   # Nasdaq MOC orders must be in (and can only be cancelled) before 15:50
CHECK_T = dt.time(16, 5)
HERE = Path(__file__).parent
LOG_CSV = paths.record("intraday_momentum_log.csv")
NEWS_LOG = paths.record("news_log.jsonl")

log = logging.getLogger("intraday")


# ---------------------------------------------------------------- pure logic (unit-tested)
def signal(prev_close: float, price_10: float) -> int:
    """+1 long, -1 short, 0 flat. Same rule as backtest_intraday.py strategy A."""
    if not prev_close or not price_10:
        return 0
    r = price_10 / prev_close - 1
    return 1 if r > 0 else -1 if r < 0 else 0


def regular_session(liquid_hours: str, day: dt.date):
    """Parse IBKR liquidHours ('20261211:0930-20261211:1600;20261212:CLOSED;...') -> (open, close) in NY, or None."""
    key = day.strftime("%Y%m%d")
    for part in liquid_hours.split(";"):
        if not part.startswith(key) or "CLOSED" in part:
            continue
        a, b = part.split("-")
        o = dt.datetime.strptime(a, "%Y%m%d:%H%M").replace(tzinfo=NY)
        c = dt.datetime.strptime(b, "%Y%m%d:%H%M").replace(tzinfo=NY)
        return o, c
    return None


def shares(net_liq: float, price: float) -> int:
    return math.floor(ALLOCATION * net_liq / price) if price > 0 else 0


# ---------------------------------------------------------------- IBKR plumbing
class Bot:
    def __init__(self, args):
        from ib_async import IB, Stock
        self.args, self.ib = args, IB()
        self.contract = Stock(SYMBOL, "SMART", "USD")
        self.acct = None
        self.prev_date = None

    # -- connection
    def connect(self):
        if self.ib.isConnected():
            return
        self.ib.connect(self.args.host, self.args.port, clientId=self.args.client_id, timeout=20)
        accts = self.ib.managedAccounts()
        if not accts or not all(a.startswith("DU") for a in accts):
            self.ib.disconnect()
            sys.exit(f"REFUSING: connected accounts {accts} are not all paper (DU...). Log in to Gateway with your paper username.")
        self.acct = accts[0]
        self.ib.qualifyContracts(self.contract)
        self.ib.reqMarketDataType(3)  # real-time if subscribed, otherwise delayed
        log.info("connected to %s (%s)%s", self.acct, "TRADING" if self.args.trade else "DRY RUN",
                 f", news filter: {getattr(self.args, 'llm', 'claude')}" if getattr(self.args, "news_filter", False) else "")
        ok, why = self.realtime()
        log.info("real-time QQQ prices: %s", "YES" if ok else f"NO ({why}) -- the 15:00 entry is skipped unless this changes")

    def realtime(self):
        """(True, "") when IBKR sends QQQ prices in real time. The entry needs it. Never raises."""
        try:
            _, ok, why = live_quote(self.ib, self.contract)
            return ok, why
        except Exception as e:
            return False, f"could not check ({e})"

    def now(self):
        return dt.datetime.now(NY)

    def wait_until(self, when: dt.datetime):
        while True:
            left = (when - self.now()).total_seconds()
            if left <= 0:
                return
            if not self.ib.isConnected():
                raise ConnectionError("lost connection to IB Gateway")
            self.ib.sleep(min(left, 30))

    # -- data
    def session_today(self, day):
        cd = self.ib.reqContractDetails(self.contract)[0]
        return regular_session(cd.liquidHours, day)

    def prev_close(self, day):
        bars = self.ib.reqHistoricalData(self.contract, "", "10 D", "1 day", "TRADES", useRTH=True, formatDate=1)
        past = [b for b in bars if b.date < day]
        self.prev_date = past[-1].date if past else None
        return past[-1].close if past else None

    def price_at(self, when: dt.datetime):
        """Close of the 1-minute bar that ends at `when` (regular hours)."""
        bars = self.ib.reqHistoricalData(self.contract, "", "1 D", "1 min", "TRADES", useRTH=True, formatDate=2)
        best = None
        for b in bars:
            end = b.date.astimezone(NY) + dt.timedelta(minutes=1)
            if end <= when:
                best = b.close
        return best

    def last_price(self):
        return self.price_at(self.now())

    def news_verdict(self, day, direction):
        """Headlines since the previous session's close -> Claude rating. Never raises."""
        try:
            start = dt.datetime.combine(self.prev_date or day - dt.timedelta(days=1), dt.time(16, 0), NY)
            heads = news_filter.fetch_headlines(self.ib, start, self.now())
        except Exception as e:
            log.error("news fetch failed: %s", e)
            heads = []
        try:
            llm = self.args.llm
            v = news_filter.rate_day(heads, direction, news_filter.load_api_key(HERE.parent, llm), provider=llm)
        except Exception as e:  # belt and braces: the news filter must never stop the bot
            v = {"rating": "normal", "confidence": 0.0, "reason": "", "key_headlines": [],
                 "error": f"{type(e).__name__}: {e}"[:300], "n_headlines": len(heads), "model": self.args.llm}
        with NEWS_LOG.open("a") as f:
            f.write(paths.to_json({"date": str(day), "direction": direction, **v,
                                "headlines": [[str(t), p, sym, h] for t, p, sym, h in heads]}) + "\n")
        return v

    def net_liq(self):
        return next(float(v.value) for v in self.ib.accountSummary(self.acct)
                    if v.tag == "NetLiquidation" and v.currency == "USD")

    def open_orders(self):
        """[(symbol, orderType, orderRef, trade)] for orders still working at IBKR."""
        return [(t.contract.symbol, t.order.orderType, t.order.orderRef, t) for t in self.ib.openTrades()]

    def cancel(self, trade):
        self.ib.cancelOrder(trade.order)

    def avg_cost(self):
        return next((float(p.avgCost) for p in self.ib.positions(self.acct) if p.contract.symbol == SYMBOL), None)

    def other_positions(self):
        return {p.contract.symbol: int(p.position) for p in self.ib.positions(self.acct)
                if p.contract.symbol != SYMBOL and p.position}

    def position(self):
        return int(sum(p.position for p in self.ib.positions(self.acct) if p.contract.symbol == SYMBOL))

    # -- orders
    def order(self, side, qty, kind="MKT"):
        from ib_async import Order
        o = Order(action=side, totalQuantity=qty, orderType=kind, tif="DAY", account=self.acct,
                  orderRef="intraday_momentum")
        t = self.ib.placeOrder(self.contract, o)
        log.info("placed %s %d %s %s", side, qty, SYMBOL, kind)
        return t

    def wait_fill(self, trade, timeout=60):
        end = time.time() + timeout
        while not trade.isDone() and time.time() < end:
            self.ib.sleep(1)
        return float(trade.orderStatus.avgFillPrice) if trade.orderStatus.status == "Filled" else None

    def flatten(self, reason):
        pos = self.position()
        if pos and self.args.trade:
            log.warning("flattening %d %s (%s)", pos, SYMBOL, reason)
            return self.wait_fill(self.order("SELL" if pos > 0 else "BUY", abs(pos)))
        return None

    # -- startup: IBKR is the truth, not memory
    def startup_check(self):
        self.pending_moc = None
        for sym, kind, ref, t in self.open_orders():
            if ref == "intraday_momentum" and sym == SYMBOL and kind == "MOC":
                self.pending_moc = t
            elif ref == "intraday_momentum":
                log.warning("startup: cancelling leftover order %s %s", sym, kind)
                self.cancel(t)
            else:
                log.info("startup: other order left alone: %s %s (%s)", sym, kind, ref or "manual")
        others = self.other_positions()
        if others:
            log.warning("startup: positions NOT managed by this bot (left alone): %s",
                        ", ".join(f"{k} {v:+d}" for k, v in sorted(others.items())))
        pos = self.position()
        if self.pending_moc is not None and not pos:
            log.warning("startup: close order pending but no %s position -> cancelled (it would open a new one)", SYMBOL)
            self.cancel(self.pending_moc)
            self.pending_moc = None
        if pos:
            log.warning("startup: found %s %+d %s", SYMBOL, pos,
                        "with its close order pending -> resuming today's trade" if self.pending_moc is not None
                        else "without a close order -> will be sold in regular hours")

    def outside_fill(self, action):
        """(price, shares) of today's QQQ fills this bot didn't place (a manual trade)."""
        return outside_fill_price(self.ib, SYMBOL, action, None, own_ref="intraday_momentum")

    def outside_change(self, s, qty, pos, moc, row):
        """The QQQ position changed outside the bot (closed by hand). Returns the exit price if our trade is over,
        else None after re-sizing the close order to what is left."""
        self.cancel(moc)                                   # a close order for shares that are gone would OPEN a position
        self.ib.sleep(2)
        if pos and (pos > 0) == (s > 0) and abs(pos) < qty:
            closed = qty - abs(pos)
            px, _ = self.outside_fill("SELL" if s > 0 else "BUY")
            log.warning("%d of %d %s closed outside the bot%s; close order re-sized to %d", closed, qty, SYMBOL,
                        f" @ {px:.2f}" if px else "", abs(pos))
            row["note"] = (row["note"] + f" {closed} closed outside the bot" + (f" @ {px:.2f}" if px else "")).strip()
            self.active_moc, self.active_qty = self.order("SELL" if s > 0 else "BUY", abs(pos), "MOC"), abs(pos)
            return None
        self.hands_off = True                              # whatever QQQ is held now is the user's: leave it alone
        px, _ = self.outside_fill("SELL" if s > 0 else "BUY")
        if px is None:
            px = self.last_price()
            row["note"] = (row["note"] + " closed outside the bot (price approx)").strip()
        else:
            row["note"] = (row["note"] + " closed outside the bot").strip()
        log.warning("%s position closed outside the bot (now %+d) -> close order cancelled, exit %s; "
                    "the bot leaves QQQ alone for the rest of today", SYMBOL, pos, px)
        return px

    def guard(self, s, entry, qty, nl, moc, at, row):
        """Safety stop until the MOC cut-off. Returns the exit price if it fired, else None.
        Also notices a position closed by hand. self.active_moc / active_qty hold the live close order and size."""
        self.active_moc, self.active_qty = moc, qty
        while self.now() < at(MOC_CUTOFF_T):
            self.ib.sleep(30)
            pos = self.position()
            if pos != s * self.active_qty:
                exit_px = self.outside_change(s, self.active_qty, pos, self.active_moc, row)
                if exit_px is not None or self.hands_off:
                    return exit_px
                continue
            moc, qty = self.active_moc, self.active_qty
            p = self.last_price()
            if p and s * (p / entry - 1) * qty * entry < -MAX_LOSS * nl:
                log.warning("safety stop hit at %.2f", p)
                self.cancel(moc)
                self.ib.sleep(2)
                row["note"] = (row["note"] + " safety stop").strip()
                return self.flatten("safety stop")
        return None

    def resume(self, day, at, moc):
        pos = self.position()
        s, qty, entry, nl = (1 if pos > 0 else -1), abs(pos), self.avg_cost(), self.net_liq()
        row = {"date": day, "prev_close": None, "price_10": None, "signal": s, "mode": "trade",
               "news_rating": "", "news_conf": "", "news_reason": "", "news_error": "", "n_headlines": "",
               "full_qty": qty, "qty": qty, "entry": entry, "exit": None, "pnl_pct": 0.0, "pnl_usd": 0.0,
               "plain_pnl_usd": 0.0, "note": "resumed after restart"}
        log.info("%s: resumed %s %d @ %s, close order kept", day, "LONG" if s > 0 else "SHORT", qty, entry)
        row["exit"] = self.guard(s, entry, qty, nl, moc, at, row)
        moc, qty = self.active_moc, self.active_qty
        row["qty"] = row["full_qty"] = qty
        self.wait_until(at(CHECK_T))
        if row["exit"] is None and moc.orderStatus.status == "Filled":
            row["exit"] = float(moc.orderStatus.avgFillPrice)
        if self.position() and not self.hands_off:
            row["note"] += " position not flat after close!"
            self.flatten("not flat after close")
        if entry and row["exit"]:
            row["pnl_pct"] = round(s * (row["exit"] / entry - 1), 6)
            row["pnl_usd"] = row["plain_pnl_usd"] = round(row["pnl_pct"] * qty * entry, 2)
        log.info("%s: resumed trade closed @ %s, P&L $%s", day, row["exit"], row["pnl_usd"])
        self.write_row(row)

    def write_row(self, row):
        out = LOG_CSV
        if out.exists() and out.open().readline().strip().split(",") != list(row):
            out = LOG_CSV.with_name(LOG_CSV.stem + "_v2.csv")  # older file with different columns: don't mix them
        new = not out.exists()
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    # -- one trading day
    def run_day(self):
        now = self.now()
        day = now.date()
        tomorrow = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0, 5), NY)
        sess = None if day.weekday() >= 5 else self.session_today(day)
        if not sess or now >= sess[1]:
            log.info("%s: no regular session left today; sleeping until tomorrow", day)
            return self.wait_until(tomorrow)
        if sess[1].time() != dt.time(16, 0):
            log.info("%s: half-day (closes %s), skipping", day, sess[1].time())
            return self.wait_until(tomorrow)

        at = lambda t: dt.datetime.combine(day, t, NY)
        self.hands_off = False                            # set when the position is closed by hand
        moc, self.pending_moc = getattr(self, "pending_moc", None), None
        if moc is not None and self.position():
            self.resume(day, at, moc)
            return self.wait_until(tomorrow)
        if self.position():
            self.wait_until(sess[0] + dt.timedelta(minutes=1))
            self.flatten("leftover position from an earlier day (no close order)")

        if now > at(ENTRY_T) + dt.timedelta(minutes=1):
            log.info("%s: started after the 15:00 entry; skipping today", day)
            return self.wait_until(tomorrow)

        self.wait_until(at(SIGNAL_T) + dt.timedelta(seconds=20))
        pc, p10 = self.prev_close(day), self.price_at(at(SIGNAL_T))
        s = signal(pc, p10)
        if self.args.long_only and s < 0:
            s = 0
        log.info("%s: prev close %s, 10:00 price %s -> signal %+d", day, pc, p10, s)
        row = {"date": day, "prev_close": pc, "price_10": p10, "signal": s, "mode": "trade" if self.args.trade else "dry-run",
               "news_rating": "", "news_conf": "", "news_reason": "", "news_error": "", "n_headlines": "",
               "full_qty": 0, "qty": 0, "entry": None, "exit": None, "pnl_pct": 0.0, "pnl_usd": 0.0,
               "plain_pnl_usd": 0.0, "note": ""}

        if s != 0:
            mult = 1.0
            if self.args.news_filter:
                self.wait_until(at(NEWS_T))
                v = self.news_verdict(day, s)
                mult = news_filter.SIZE[v["rating"]]
                row.update(news_rating=v["rating"], news_conf=v["confidence"], news_reason=v["reason"],
                           news_error=v["error"], n_headlines=v["n_headlines"])
                log.info("%s: news filter -> %s (x%.1f) conf %.2f | %s %s", day, v["rating"], mult,
                         v["confidence"], v["reason"], f"[error: {v['error']}]" if v["error"] else "")

            self.wait_until(at(ENTRY_T))
            nl, px = self.net_liq(), self.last_price()
            full = shares(nl, px)
            qty = math.floor(full * mult)
            row["full_qty"], row["qty"] = full, qty
            side, exit_side = ("BUY", "SELL") if s > 0 else ("SELL", "BUY")
            moc = None
            live, why = self.realtime() if (self.args.trade and qty > 0) else (True, "")
            if not live:
                log.warning("%s: NOT entering %s %d QQQ: %s -- trades need real-time prices", day, side, qty, why)
                row["note"] = f"no real-time prices ({why}); not traded"
            if self.args.trade and qty > 0 and live:
                entry = self.wait_fill(self.order(side, qty))
                if entry is None:
                    row["note"] = "entry not filled in 60s"
                    log.error(row["note"])
                    self.flatten("entry timeout")
                else:
                    row["entry"] = entry
                    moc = self.order(exit_side, qty, "MOC")
                    row["exit"] = self.guard(s, entry, qty, nl, moc, at, row)
                    moc, qty = self.active_moc, self.active_qty
                    row["qty"] = qty
            else:
                # no order (dry run, news filter said avoid, or 0 shares): track the hypothetical trade at the 15:00 price
                row["entry"] = px
                if qty == 0:
                    row["note"] = "skipped by news filter" if mult == 0 else "size is 0 shares; no order"

            self.wait_until(at(CHECK_T))
            if row["exit"] is None and moc is not None and moc.orderStatus.status == "Filled":
                row["exit"] = float(moc.orderStatus.avgFillPrice)
            if row["exit"] is None and row["entry"]:
                row["exit"] = self.price_at(at(dt.time(16, 0)))  # no live MOC fill: use the 16:00 close
            if self.position() and not self.hands_off:
                row["note"] += " position not flat after close!"
                self.flatten("not flat after close")
            if row["entry"] and row["exit"]:
                row["pnl_pct"] = round(s * (row["exit"] / row["entry"] - 1), 6)
                row["pnl_usd"] = round(row["pnl_pct"] * qty * row["entry"], 2)             # what the bot did
                row["plain_pnl_usd"] = round(row["pnl_pct"] * full * row["entry"], 2)      # without the news filter
            log.info("%s: %s %d/%d @ %s -> %s, P&L $%s (plain strategy $%s, %.3f%%)", day, "LONG" if s > 0 else "SHORT",
                     qty, full, row["entry"], row["exit"], row["pnl_usd"], row["plain_pnl_usd"], 100 * row["pnl_pct"])
        else:
            row["note"] = "no trade (flat signal)"

        self.write_row(row)
        return self.wait_until(tomorrow)

    def run(self):
        checked = False
        while True:
            try:
                self.connect()
                if not checked:
                    self.startup_check()
                    checked = True
                self.run_day()
                if self.args.once:
                    return
            except (ConnectionError, OSError, TimeoutError) as e:
                log.error("connection problem: %s; retrying in 60s", e)
                try:
                    self.ib.disconnect()
                except Exception:
                    pass
                time.sleep(60)
            except SystemExit:
                raise
            except Exception:   # any other surprise: never let it stop the bot with a position unwatched
                log.exception("unexpected error -- the bot keeps running, rechecks IBKR and retries in 30s")
                checked = False     # redo the startup check (resumes a trade whose close order is pending)
                time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4002, help="4002 Gateway paper, 7497 TWS paper")
    ap.add_argument("--client-id", type=int, default=19)
    ap.add_argument("--trade", action="store_true", help="place paper orders (default: dry run)")
    ap.add_argument("--long-only", action="store_true", help="never go short")
    ap.add_argument("--once", action="store_true", help="run a single day then exit")
    ap.add_argument("--news-filter", action="store_true",
                    help="ask an LLM to rate today's news at 14:50 ET: normal=full size, cautious=half, avoid=skip")
    ap.add_argument("--llm", choices=list(news_filter.PROVIDERS), default="claude",
                    help="which LLM the news filter uses (see news_filter.py for the key each one needs)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(paths.logfile("intraday_momentum_bot.log"))])
    loaded = news_filter.load_dotenv(HERE.parent)
    if loaded:
        log.info("loaded from .env: %s", ", ".join(loaded))   # names only, never values
    if args.news_filter and os.environ.get("NEWS_LLM_MODEL"):
        log.info("news filter model: %s", os.environ["NEWS_LLM_MODEL"])
    try:
        Bot(args).run()
    except KeyboardInterrupt:
        log.info("stopped by user")


if __name__ == "__main__":
    main()
