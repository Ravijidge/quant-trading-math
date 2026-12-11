"""Bot 2 of 2 -- pattern trader. Acts on news_suggester.py's suggestions only when the price pattern confirms them.

Every 60 seconds, whenever the US market is open (23 hours a day):
  1. reads new suggestions from suggestions.jsonl (written by news_suggester.py)
  2. EXIT suggestions: if it holds that stock, closes the position right away (no pattern needed: it reduces risk)
  3. BUY / SELL suggestions carry an ENTRY LIMIT set by the AI (the furthest price still worth entering at).
     While the price is beyond it, the bot keeps waiting (the price may come back before expiry); entries are
     LIMIT orders at that price, never market orders. Suggestions also wait up to their expiry (30 min) for
     MOMENTUM CONFIRMATION on 1-minute bars:
       BUY : last price above the session VWAP, up over the last 15 minutes, and 15-minute volume at least
             VOLUME_MULT x the average 15-minute volume of the hour before
       SELL: the mirror image (below VWAP, down over 15 minutes, same volume test) -> short
     Confirmed -> enters with POSITION_PCT of net liquidation; not confirmed in time -> the suggestion expires.
  4. manages open positions every minute: -2% stop, +4% target, 2 hours max, flat before the 20:00 ET break and
     the weekend (same rules as the earlier news bot)

  5. PATTERN-ONLY trading (no news), if --pattern-slots > 0 (default 1): scans the watchlist in rotation
     (SCAN_PER_MIN stocks a minute) for a STRICTER pattern -- VWAP side, a 15-minute move of at least 0.3%, and
     at least 2x volume -- and enters at most --pattern-slots such positions. News keeps priority: if all slots
     are full when a news trade confirms, the oldest pattern-only position is closed ("bumped for news").
     Every trade is labelled "news" or "pattern-only" in pattern_trades_log.csv.

Limits: at most MAX_OPEN positions, one entry per stock per day, never QQQ (the QQQ bot's).
Startup: checks IBKR first -- resumes positions it remembers, adopts watchlist / recently-suggested stocks it
doesn't, forgets positions that are gone, cancels its own leftover orders, leaves everything else alone.
Refuses to run unless every account is a paper account (ID starts with "DU").

    python strategies/pattern_trader.py            # dry run
    python strategies/pattern_trader.py --trade    # paper orders
Files: strategies/records/ pattern_trades_log.csv (closed trades), pattern_decisions.jsonl (what it did with each
suggestion) and pnl_log.csv (every position's P&L and today's totals after every run); strategies/state/ pattern_trader_state.json (memory); strategies/logs/ pattern_trader.log.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import math
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from qtmath import level09_microstructure as micro  # noqa: E402
import paths  # noqa: E402
import vwap_reversion as V  # noqa: E402
from trading_rules import (FLATTEN_BEFORE, MAX_OPEN, POSITION_PCT, exit_reason, in_segments,  # noqa: E402
                           live_quote, load_watchlist, outside_fill_price)

NY = ZoneInfo("America/New_York")
HERE = Path(__file__).parent
SUGGESTIONS = paths.record("suggestions.jsonl")          # written by news_suggester.py
STATE = paths.state("pattern_trader_state.json")
TRADES_CSV = paths.record("pattern_trades_log.csv")
DECISIONS = paths.record("pattern_decisions.jsonl")
RATINGS = paths.record("suggester_ratings.jsonl")     # every headline the news suggester rated (news filter for reversion)
PNL_CSV = paths.record("pnl_log.csv")        # positions and profit/loss after every run
ORDERS = paths.record("orders.jsonl")        # every order, fill, commission, cancel and final status (source of truth)
FILL_WAIT_SEC = 60                           # how long an order may work before the unfilled rest is cancelled
POLL_SEC = 60
VOLUME_MULT = 1.5
LOOKBACK_MIN = 15
MIN_BARS = LOOKBACK_MIN + 60
NEVER_TRADE = {"QQQ"}
# Pattern-only trading (no news): stricter pattern, limited slots, scanned in rotation
SOLO_VOLUME_MULT = 2.0
SOLO_MIN_MOVE = 0.003        # at least 0.3% over the last 15 minutes
SCAN_PER_MIN = 7             # watchlist stocks checked per minute (each stock about every 3 minutes)
BARS_TIMEOUT_SEC = 15        # IBKR normally answers in about a second

log = logging.getLogger("pattern_trader")


# ---------------------------------------------------------------- pure logic (unit-tested)
def session_start(now: dt.datetime) -> dt.datetime:
    """Start of the current exchange session: 04:00 ET (day session) or 21:00 ET (night session)."""
    if now.time() >= dt.time(21, 0):
        return now.replace(hour=21, minute=0, second=0, microsecond=0)
    if now.time() < dt.time(4, 0):
        return (now - dt.timedelta(days=1)).replace(hour=21, minute=0, second=0, microsecond=0)
    return now.replace(hour=4, minute=0, second=0, microsecond=0)


def momentum_confirms(bars, action: str, start: dt.datetime, vol_mult: float = None,
                      min_move: float = 0.0) -> tuple[bool, dict]:
    """bars: [(time, high, low, close, volume)] 1-minute, oldest first. Returns (confirmed, details).
    News confirmation uses the defaults; pattern-only trading passes stricter vol_mult / min_move."""
    vol_mult = VOLUME_MULT if vol_mult is None else vol_mult
    b = [x for x in bars if x[0] >= start]
    if len(b) < MIN_BARS:
        return False, {"why": f"only {len(b)} bars this session (need {MIN_BARS})"}
    h, l, c, v = (np.array([x[i] for x in b], dtype=float) for i in (1, 2, 3, 4))
    if v.sum() <= 0:
        return False, {"why": "no volume"}
    vw = micro.vwap((h + l + c) / 3, v)
    last = c[-1]
    move = last / c[-1 - LOOKBACK_MIN] - 1
    recent = v[-LOOKBACK_MIN:].sum()
    before = v[-LOOKBACK_MIN - 60:-LOOKBACK_MIN].sum() / 4
    rel_vol = recent / before if before > 0 else 0.0
    d = {"last": round(last, 4), "vwap": round(vw, 4), "move_15m": round(move, 5), "rel_volume": round(rel_vol, 2)}
    if action == "BUY":
        ok = last > vw and move > min_move and rel_vol >= vol_mult
    else:
        ok = last < vw and move < -min_move and rel_vol >= vol_mult
    if not ok:
        miss = []
        if (last > vw) != (action == "BUY"):
            miss.append("wrong side of VWAP")
        if (move > min_move) != (action == "BUY") or (action == "SELL" and move >= -min_move):
            miss.append("15-min move too small or against" if min_move else "15-min move against")
        if rel_vol < vol_mult:
            miss.append(f"volume {rel_vol:.1f}x < {vol_mult}x")
        d["why"] = ", ".join(miss)
    return ok, d


def read_suggestions(path: Path, done: set) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue
        if s.get("id") and s["id"] not in done and s.get("ticker") and s.get("action") in ("BUY", "SELL"):
            out.append(s)
    return out


# ---------------------------------------------------------------- the bot
class PatternTrader:
    def __init__(self, args):
        self.args, self.ib, self.acct, self.contracts = args, None, None, {}
        self.state = {"done": {}, "pending": [], "open": {}, "day": "", "traded_today": [], "scan_pos": 0,
                      "realized_today": 0.0}
        self.last_px = {}
        self.blocked = {}            # stock -> (when, why) entries were refused for lack of real-time prices
        if STATE.exists():
            try:
                self.state.update(json.loads(STATE.read_text()))
            except Exception as e:
                log.error("could not read %s (%s); starting fresh", STATE.name, e)

    # -- IBKR plumbing (overridden in tests)
    def now(self):
        return dt.datetime.now(NY)

    def sleep(self, sec):
        self.ib.sleep(sec)

    def connect(self):
        from ib_async import IB
        if self.ib is None:
            self.ib = IB()
        if self.ib.isConnected():
            return
        self.ib.connect(self.args.host, self.args.port, clientId=self.args.client_id, timeout=20)
        accts = self.ib.managedAccounts()
        if not accts or not all(a.startswith("DU") for a in accts):
            self.ib.disconnect()
            sys.exit(f"REFUSING: connected accounts {accts} are not all paper (DU...).")
        self.acct = accts[0]
        self.ib.reqMarketDataType(3)
        self.contract("SPY")
        if not getattr(self, "_events_on", False):
            self.ib.execDetailsEvent += self.on_fill
            self.ib.commissionReportEvent += self.on_commission
            self._events_on = True
        if self.reversion():
            log.info("connected to %s (%s), strategy: VWAP mean reversion (up to %d positions, regular hours only)",
                     self.acct, "TRADING" if self.args.trade else "DRY RUN", MAX_OPEN)
        else:
            log.info("connected to %s (%s), strategy: momentum, pattern-only slots: %s of %d", self.acct,
                     "TRADING" if self.args.trade else "DRY RUN", getattr(self.args, "pattern_slots", 0), MAX_OPEN)

    def reversion(self):
        return getattr(self.args, "strategy", "momentum") == "reversion"

    def contract(self, sym):
        from ib_async import Stock
        if sym not in self.contracts:
            c = Stock(sym, "SMART", "USD")
            self.contracts[sym] = c if (self.ib.qualifyContracts(c) and c.conId) else None
        return self.contracts[sym]

    def session(self):
        cd = self.ib.reqContractDetails(self.contract("SPY"))[0]
        now = self.now()
        if in_segments(cd.liquidHours, now):
            return "rth"
        return "ext" if in_segments(cd.tradingHours, now) else "closed"

    def bars(self, sym):
        c = self.contract(sym)
        if c is None:
            return []
        data = self.ib.reqHistoricalData(c, "", "1 D", "1 min", "TRADES", useRTH=False, formatDate=2,
                                         timeout=BARS_TIMEOUT_SEC) or []
        return [(b.date.astimezone(NY), b.high, b.low, b.close, b.volume) for b in data]

    def quote(self, sym):
        t = self.ib.reqTickers(self.contract(sym))[0]
        px = t.marketPrice()
        return t.bid, t.ask, (px if px == px else t.close)

    def live(self, sym):
        """(True, "") only when IBKR sends this stock's prices in real time. New trades need it."""
        c = self.contract(sym)
        if c is None:
            return False, "unknown contract"
        _, ok, why = live_quote(self.ib, c)
        return ok, why

    def realtime_ok(self, sym):
        """Checks real-time data before an entry; logs (at most every 30 min per stock) when it blocks one."""
        ok, why = self.live(sym)
        if ok:
            self.blocked.pop(sym, None)
            return True
        last = self.blocked.get(sym)
        if last is None or (self.now() - last[0]).total_seconds() >= 1800:
            log.warning("NOT opening %s: %s -- new trades need real-time prices", sym, why)
            self.blocked[sym] = (self.now(), why)
        return False

    def net_liq(self):
        return next(float(v.value) for v in self.ib.accountSummary(self.acct)
                    if v.tag == "NetLiquidation" and v.currency == "USD")

    def broker_positions(self):
        out = {}
        for p in self.ib.positions(self.acct):
            if p.contract.secType == "STK" and p.position:
                q, _ = out.get(p.contract.symbol, (0, 0.0))
                out[p.contract.symbol] = (q + int(p.position), float(p.avgCost))
        return out

    def open_orders(self):
        return [(t.contract.symbol, t.order.orderType, t.order.orderRef, t) for t in self.ib.openTrades()]

    def cancel(self, trade):
        self.ib.cancelOrder(trade.order)

    def place(self, sym, side, qty, sess, limit=None, purpose=""):
        """Send an order and wait. Returns (filled_qty, avg_price) -- possibly a PARTIAL fill -- or None if nothing
        filled. Every step goes to records/orders.jsonl."""
        from ib_async import Order
        bid, ask, last = self.quote(sym)
        if limit:            # the AI's entry limit: never pay more (BUY) / sell for less (SELL)
            o = Order(action=side, totalQuantity=qty, orderType="LMT", lmtPrice=round(float(limit), 2), tif="DAY",
                      outsideRth=(sess != "rth"), account=self.acct, orderRef="pattern_trader")
        elif sess == "rth":
            o = Order(action=side, totalQuantity=qty, orderType="MKT", tif="DAY", account=self.acct,
                      orderRef="pattern_trader")
        else:
            ref = (ask if side == "BUY" else bid) or last
            o = Order(action=side, totalQuantity=qty, orderType="LMT", lmtPrice=round(ref * (1.002 if side == "BUY" else 0.998), 2),
                      tif="DAY", outsideRth=True, account=self.acct, orderRef="pattern_trader")
        t = self.ib.placeOrder(self.contract(sym), o)
        self.ledger("submitted", sym, side=side, qty=qty, order_type=o.orderType, limit=o.lmtPrice if o.orderType == "LMT" else None,
                    session=sess, purpose=purpose, order_id=t.order.orderId)
        end = time.time() + FILL_WAIT_SEC
        while not t.isDone() and time.time() < end:
            self.ib.sleep(1)
        if not t.isDone():
            self.ledger("cancel_requested", sym, order_id=t.order.orderId, filled_so_far=float(t.orderStatus.filled or 0))
            self.ib.cancelOrder(t.order)
            end = time.time() + 10                       # wait for IBKR to confirm, so the filled count is final
            while not t.isDone() and time.time() < end:
                self.ib.sleep(0.5)
        filled = int(float(t.orderStatus.filled or 0))
        avg = float(t.orderStatus.avgFillPrice or 0)
        self.ledger("final", sym, order_id=t.order.orderId, status=t.orderStatus.status, side=side, qty=qty,
                    filled=filled, avg_price=avg or None, purpose=purpose)
        if filled <= 0:
            log.error("%s %d %s not filled (%s)", side, qty, sym, t.orderStatus.status)
            return None
        if filled < qty:
            log.warning("%s %s PARTIAL fill: %d of %d @ %.4f (rest cancelled)", side, sym, filled, qty, avg)
        return filled, avg

    def ledger(self, event, sym, **fields):
        """Append one timestamped line to records/orders.jsonl. Never raises."""
        try:
            with ORDERS.open("a", encoding="utf-8") as f:
                f.write(paths.to_json({"at": self.now().isoformat(timespec="milliseconds"), "event": event,
                                       "symbol": sym, "mode": "trade" if self.args.trade else "dry-run", **fields}) + "\n")
        except Exception as e:
            log.error("could not write order ledger: %s", e)

    def on_fill(self, trade, fill):
        """IBKR execution event: every fill of our orders, including late ones after a cancel."""
        if getattr(trade.order, "orderRef", "") != "pattern_trader":
            return
        e = fill.execution
        self.ledger("fill", trade.contract.symbol, order_id=trade.order.orderId, exec_id=e.execId, side=e.side,
                    shares=float(e.shares), price=float(e.price), exec_time=str(e.time), cum_qty=float(e.cumQty),
                    avg_price=float(e.avgPrice), exchange=e.exchange)

    def on_commission(self, trade, fill, report):
        if getattr(trade.order, "orderRef", "") != "pattern_trader":
            return
        self.ledger("commission", trade.contract.symbol, order_id=trade.order.orderId, exec_id=report.execId,
                    commission=float(getattr(report, "commissionAndFees", 0) or getattr(report, "commission", 0) or 0),
                    currency=report.currency)

    # -- bookkeeping
    def save(self):
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(paths.to_json(self.state, indent=1))
        tmp.replace(STATE)

    def decision(self, sug, outcome, **extra):
        with DECISIONS.open("a", encoding="utf-8") as f:
            f.write(paths.to_json({"at": self.now().isoformat(timespec="seconds"), "suggestion": sug.get("id"),
                                "ticker": sug.get("ticker"), "action": sug.get("action"), "kind": sug.get("kind"),
                                "outcome": outcome, **extra}) + "\n")
        log.info("%s %s %s: %s %s", sug.get("action"), sug.get("ticker"), sug.get("kind"), outcome,
                 extra.get("why", "") or "")

    def record(self, sym, pos, exit_px, why):
        exit_px, pos["entry"] = float(exit_px), float(pos["entry"])
        pnl_pct = pos["side"] * (exit_px / pos["entry"] - 1)
        row = {"symbol": sym, "side": "LONG" if pos["side"] > 0 else "SHORT", "qty": pos["qty"],
               "opened": pos["opened"], "entry": pos["entry"], "closed": self.now().isoformat(timespec="seconds"),
               "exit": exit_px, "exit_reason": why, "pnl_pct": round(pnl_pct, 5),
               "pnl_usd": round(pnl_pct * pos["qty"] * pos["entry"], 2), "mode": pos.get("mode", ""),
               "source": pos.get("source", "news"),
               "suggestion": pos.get("suggestion", ""), "headline": pos.get("headline", ""),
               "news_reason": pos.get("reason", ""), "pattern": paths.to_json(pos.get("pattern", {}))}
        new = not TRADES_CSV.exists()
        with TRADES_CSV.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.state["realized_today"] = round(self.state.get("realized_today", 0.0) + row["pnl_usd"], 2)
        log.info("CLOSED %s %s %d: %s -> %s (%s) P&L $%s", row["side"], sym, pos["qty"], pos["entry"], exit_px, why,
                 row["pnl_usd"])

    def outside_fill(self, sym, action, since):
        """(price, shares) of fills for sym that this bot didn't place, e.g. a manual close in TWS or the app."""
        return outside_fill_price(self.ib, sym, action, since, own_ref="pattern_trader")

    def record_outside_close(self, sym, pos, closed_qty):
        """A position (or part) was closed by hand: write it to the trades log and realized P&L like any exit,
        at the price IBKR actually filled it (or the current price if IBKR doesn't report the fill)."""
        try:
            opened = dt.datetime.fromisoformat(pos["opened"])
        except (KeyError, ValueError, TypeError):
            opened = None
        px, _ = self.outside_fill(sym, "SELL" if pos["side"] > 0 else "BUY", opened)
        why = "closed outside the bot"
        if px is None:
            px = self.last_px.get(sym) or self.quote(sym)[2]
            why += " (price approx: fill not found)"
        if not px or px != px:
            log.error("%s: closed outside the bot but no price to record it at; P&L not counted", sym)
            return
        self.ledger("outside_close", sym, qty=pos["side"] * closed_qty, price=float(px), reason=why)
        self.record(sym, {**pos, "qty": closed_qty}, px, why)
        self.state.setdefault("traded_today", [])
        if sym not in self.state["traded_today"]:
            self.state["traded_today"].append(sym)          # don't jump straight back in today

    # -- IBKR is the truth: checked at startup and every minute
    def reconcile(self, startup=True):
        """Match memory to IBKR's positions. Startup also cancels leftover orders and lists other positions."""
        if not self.args.trade:
            if startup:
                for sym in [s_ for s_, p in self.state["open"].items() if p.get("mode") == "trade"]:
                    del self.state["open"][sym]
            return
        tag = "startup" if startup else "sync"
        broker = self.broker_positions()
        recent = {x.get("ticker") for x in read_suggestions(SUGGESTIONS, set())}
        mine = (set(load_watchlist()) | set(self.state["open"]) | recent) - NEVER_TRADE
        changed = False
        for sym, pos in list(self.state["open"].items()):
            qty, _ = broker.get(sym, (0, 0.0))
            if qty == 0 or (qty > 0) != (pos["side"] > 0):
                log.warning("%s: %s closed outside the bot (in memory, not at IBKR) -> recorded and forgotten", tag, sym)
                self.ledger("position_forgotten", sym, memory_qty=pos["side"] * pos["qty"], ibkr_qty=qty, by=tag)
                self.record_outside_close(sym, pos, pos["qty"])
                del self.state["open"][sym]
                changed = True
            elif abs(qty) < pos["qty"]:
                log.warning("%s: %s qty %d in memory, %d at IBKR -> part closed outside the bot, recorded", tag, sym,
                            pos["qty"], abs(qty))
                self.ledger("position_qty_fixed", sym, memory_qty=pos["qty"], ibkr_qty=abs(qty), by=tag)
                self.record_outside_close(sym, pos, pos["qty"] - abs(qty))
                pos["qty"] = abs(qty)
                changed = True
            elif abs(qty) > pos["qty"]:
                log.warning("%s: %s qty %d in memory, %d at IBKR -> using IBKR", tag, sym, pos["qty"], abs(qty))
                self.ledger("position_qty_fixed", sym, memory_qty=pos["qty"], ibkr_qty=abs(qty), by=tag)
                pos["qty"] = abs(qty)
                changed = True
            elif startup:
                log.info("startup: resuming %s %s %d @ %s", "LONG" if pos["side"] > 0 else "SHORT", sym, pos["qty"], pos["entry"])
        now = self.now().isoformat()
        for sym, (qty, cost) in broker.items():
            if sym in mine and sym not in self.state["open"]:
                self.state["open"][sym] = {"side": 1 if qty > 0 else -1, "qty": abs(qty), "entry": round(cost, 4),
                                           "opened": now, "headline": f"(adopted from IBKR at {tag})", "mode": "trade"}
                log.warning("%s: adopted %s %s %d @ avg cost %.2f -- position found at IBKR that wasn't in memory",
                            tag, "LONG" if qty > 0 else "SHORT", sym, abs(qty), cost)
                self.ledger("position_adopted", sym, ibkr_qty=qty, avg_cost=cost, by=tag)
                changed = True
        if startup:
            others = {s_: q for s_, (q, _) in broker.items() if s_ not in self.state["open"]}
            if others:
                log.warning("startup: positions NOT managed by this bot (left alone): %s",
                            ", ".join(f"{s_} {q:+d}" for s_, q in sorted(others.items())))
            for sym, kind, ref, trade in self.open_orders():
                if ref == "pattern_trader":
                    log.warning("startup: cancelling leftover order %s %s", sym, kind)
                    self.ledger("cancel_requested", sym, order_id=getattr(getattr(trade, "order", None), "orderId", None),
                                reason="leftover at startup")
                    self.cancel(trade)
        if changed or startup:
            self.save()

    # -- one minute
    def held_qty(self, sym):
        if not self.args.trade:
            p = self.state["open"].get(sym)
            return p["side"] * p["qty"] if p else 0
        return self.broker_positions().get(sym, (0, 0.0))[0]

    def close(self, sym, sess, why):
        """Close the position. True when fully closed; a partial exit records the closed part and keeps the rest."""
        pos = self.state["open"].get(sym)
        if self.args.trade:
            qty = self.held_qty(sym)
            if qty == 0 or (pos and (qty > 0) != (pos["side"] > 0)):
                log.warning("%s: no matching position at IBKR -> forgotten, no order sent", sym)
                self.state["open"].pop(sym, None)
                return False
            res = self.place(sym, "SELL" if qty > 0 else "BUY", abs(qty), sess, purpose=f"exit {why}")
            if res is None:
                return False
            filled, fill = res
            if pos is None:
                pos = {"side": 1 if qty > 0 else -1, "qty": abs(qty), "entry": fill, "opened": self.now().isoformat()}
            pos["qty"] = abs(qty)
            if filled < abs(qty):
                self.record(sym, {**pos, "qty": filled}, fill, f"{why} (partial)")
                pos["qty"] = abs(qty) - filled
                self.state["open"][sym] = pos
                self.save()
                log.warning("%s: %d of %d closed, %d still open -- retrying next minute", sym, filled, abs(qty), pos["qty"])
                return False
        else:
            if pos is None:
                return False
            fill = self.quote(sym)[2]
        self.record(sym, pos, fill, why)
        self.state["open"].pop(sym, None)
        self.save()
        return True

    def manage_exits(self, sess):
        for sym, pos in list(self.state["open"].items()):
            price = self.quote(sym)[2]
            if not price or price != price:
                continue
            self.last_px[sym] = float(price)
            if pos.get("source") == "vwap-reversion":
                now = self.now()
                vwap = V.session_vwap(self.bars(sym), now.date())
                why = V.reversion_exit(pos["side"], float(pos["entry"]), dt.datetime.fromisoformat(pos["opened"]),
                                       float(price), vwap, now)
                if why == "vwap target":
                    log.info("%s back at VWAP %.2f (price %.2f)", sym, vwap, price)
            else:
                why = exit_reason(pos, price, self.now())
            if why:
                self.close(sym, sess, why)

    def handle(self, sug, sess):
        """Returns True when the suggestion is finished (acted on or dropped), False to keep waiting."""
        sym, act = sug["ticker"], sug["action"]
        now = self.now()
        if sym in NEVER_TRADE:
            self.decision(sug, "dropped", why="never trades QQQ")
            return True
        held = self.held_qty(sym)
        wants = 1 if act == "BUY" else -1
        if held and (held > 0) != (wants > 0):          # suggestion goes against what we hold -> exit now
            ok = self.close(sym, sess, "news exit")
            self.decision(sug, "exited" if ok else "exit failed")
            return ok
        if sug.get("kind") == "exit":
            self.decision(sug, "dropped", why="nothing held to exit")
            return True
        if held:
            self.decision(sug, "dropped", why="already holding in that direction")
            return True
        if self.reversion():
            self.decision(sug, "dropped", why="reversion strategy takes no news entries (news only blocks fading)")
            return True
        if sym in self.state["traded_today"]:
            self.decision(sug, "dropped", why="already traded today")
            return True
        if self.near_break(now):
            return False
        if len(self.state["open"]) >= MAX_OPEN and not self.solo_positions():
            return False                                  # wait: a slot may free up before it expires
        limit = sug.get("entry_limit")
        if limit:
            px = self.quote(sym)[2]
            if not px or px != px:
                return False
            if (act == "BUY" and px > limit) or (act == "SELL" and px < limit):
                log.info("waiting %s %s: price %.2f is beyond the AI limit %.2f", act, sym, px, limit)
                return False
        ok, info = momentum_confirms(self.bars(sym), act, session_start(now))
        if not ok:
            log.info("waiting %s %s: %s", act, sym, info.get("why"))
            return False
        if len(self.state["open"]) >= MAX_OPEN:           # news has priority: make room by closing a pattern-only trade
            victim = min(self.solo_positions(), key=lambda s_: self.state["open"][s_]["opened"])
            log.info("making room for news trade %s: closing pattern-only %s", sym, victim)
            if not self.close(victim, sess, "bumped for news") and victim in self.state["open"]:
                return False
        res = self.open_position(sym, wants, sess, "news", info, sug, limit=limit)
        if res is None:
            sug["waiting_on"] = ("no real-time prices: " + self.blocked[sym][1]) if sym in self.blocked else "entry order not filled"
            return False
        if res is False:
            self.decision(sug, "dropped", why="no price / size 0")
            return True
        self.decision(sug, "entered", qty=res[0], price=res[1], pattern=info, entry_limit=limit)
        return True

    def near_break(self, now):
        return FLATTEN_BEFORE <= now.time() < dt.time(21, 0) or (now.weekday() == 4 and now.time() >= FLATTEN_BEFORE)

    def solo_positions(self):
        return [s_ for s_, p in self.state["open"].items() if p.get("source") == "pattern-only"]

    def open_position(self, sym, wants, sess, source, info, sug=None, limit=None):
        """Size and enter. Returns (qty, fill), False if it can't be sized, None if the order didn't fill
        or prices aren't real-time (try again later)."""
        if not self.realtime_ok(sym):
            return None
        price = self.quote(sym)[2]
        qty = math.floor(POSITION_PCT * self.net_liq() / price) if price and price == price else 0
        if qty <= 0:
            return False
        if self.args.trade:
            res = self.place(sym, "BUY" if wants > 0 else "SELL", qty, sess, limit, purpose=f"entry {source}")
            if res is None:
                return None
            qty, fill = res                                   # what actually filled (may be partial)
        else:
            fill = min(price, limit) if (limit and wants > 0) else max(price, limit) if limit else price
        fill = float(fill)
        info = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in info.items()}
        self.state["open"][sym] = {"side": wants, "qty": qty, "entry": fill, "opened": self.now().isoformat(),
                                   "mode": "trade" if self.args.trade else "dry-run", "source": source,
                                   "suggestion": (sug or {}).get("id", ""), "headline": (sug or {}).get("headline", ""),
                                   "reason": (sug or {}).get("reason", ""), "pattern": info,
                                   "entry_limit": limit}
        self.state["traded_today"].append(sym)
        self.save()                                       # remember the position before anything else can go wrong
        log.info("OPENED %s %s %d @ %s [%s] (pattern %s)", "LONG" if wants > 0 else "SHORT", sym, qty, fill, source, info)
        return qty, fill

    def scan_patterns(self, sess):
        """Pattern-only trading: no news needed, stricter pattern, at most --pattern-slots positions."""
        slots = getattr(self.args, "pattern_slots", 0)
        now = self.now()
        if slots <= 0 or len(self.solo_positions()) >= slots or len(self.state["open"]) >= MAX_OPEN or self.near_break(now):
            return
        busy = set(self.state["open"]) | set(self.state["traded_today"]) | {x["ticker"] for x in self.state["pending"]}
        cands = [x for x in load_watchlist() if x not in busy and x not in NEVER_TRADE]
        if not cands:
            return
        i = self.state.get("scan_pos", 0) % len(cands)
        batch = (cands[i:] + cands[:i])[:SCAN_PER_MIN]
        start = session_start(now)
        for sym in batch:
            self.state["scan_pos"] = i = i + 1       # advance only past stocks actually checked
            if self.held_qty(sym):
                continue
            bars = self.bars(sym)
            if not bars:      # no data (IBKR data service down or timed out): don't wait on the rest this minute
                if not getattr(self, "warned_no_bars", False):
                    log.warning("no price bars from IBKR for %s (its historical data service may be down); "
                                "pattern checks pause until it answers -- restarting IB Gateway usually fixes it", sym)
                    self.warned_no_bars = True
                return
            if getattr(self, "warned_no_bars", False):
                log.info("IBKR price bars are answering again")
                self.warned_no_bars = False
            for act, wants in (("BUY", 1), ("SELL", -1)):
                ok, info = momentum_confirms(bars, act, start, SOLO_VOLUME_MULT, SOLO_MIN_MOVE)
                if ok:
                    res = self.open_position(sym, wants, sess, "pattern-only", info)
                    if res:
                        self.decision({"id": "", "ticker": sym, "action": act, "kind": "pattern-only"}, "entered",
                                      qty=res[0], price=res[1], pattern=info)
                    return                                # at most one pattern-only entry per minute

    def recent_news(self, now):
        """Tickers with a headline rated by the news suggester in the last V.NEWS_QUIET_MIN minutes."""
        out = set()
        if not RATINGS.exists():
            return out
        cutoff = now - dt.timedelta(minutes=V.NEWS_QUIET_MIN)
        for line in RATINGS.read_text(encoding="utf-8").splitlines()[-500:]:
            try:
                r = json.loads(line)
                if r.get("ticker") and dt.datetime.fromisoformat(r["at"]) >= cutoff:
                    out.add(r["ticker"].upper())
            except (ValueError, KeyError, TypeError):
                continue
        return out

    def scan_reversion(self, sess):
        """VWAP mean reversion: fade calm, stretched moves without news. Regular hours only."""
        now = self.now()
        if sess != "rth" or len(self.state["open"]) >= MAX_OPEN or self.near_break(now):
            return
        if not (V.FIRST_ENTRY <= now.time() < V.LAST_ENTRY):
            return
        news = self.recent_news(now)
        busy = set(self.state["open"]) | set(self.state["traded_today"])
        cands = [x for x in load_watchlist() if x not in busy and x not in NEVER_TRADE]
        if not cands:
            return
        i = self.state.get("scan_pos", 0) % len(cands)
        batch = (cands[i:] + cands[:i])[:SCAN_PER_MIN]
        for sym in batch:
            self.state["scan_pos"] = i = i + 1
            if self.held_qty(sym):
                continue
            if sym in news:
                log.debug("%s skipped: news in the last %d min", sym, V.NEWS_QUIET_MIN)
                continue
            bars = self.bars(sym)
            if not bars:
                if not getattr(self, "warned_no_bars", False):
                    log.warning("no price bars from IBKR for %s; reversion checks pause until it answers", sym)
                    self.warned_no_bars = True
                return
            self.warned_no_bars = False
            act, info = V.reversion_signal(bars, now)
            if not act:
                continue
            wants = 1 if act == "BUY" else -1
            log.info("%s stretched %.2f%% from VWAP (z %.1f, volume %.1fx) and turning -> %s", sym, info["dev_pct"],
                     info["z"], info["rel_volume"], act)
            res = self.open_position(sym, wants, sess, "vwap-reversion", info)
            if res:
                self.decision({"id": "", "ticker": sym, "action": act, "kind": "vwap-reversion"}, "entered",
                              qty=res[0], price=res[1], pattern=info)
            return                                    # at most one new entry per minute

    def pnl_snapshot(self):
        """Log and record every open position's P&L plus today's totals."""
        now = self.now().isoformat(timespec="seconds")
        rows, parts, unreal = [], [], 0.0
        for sym, pos in sorted(self.state["open"].items()):
            px = self.last_px.get(sym)
            if px is None:
                px = self.quote(sym)[2]
                if not px or px != px:
                    continue
                px = float(px)
            pnl = pos["side"] * (px / pos["entry"] - 1) * pos["qty"] * pos["entry"]
            unreal += pnl
            side = "LONG" if pos["side"] > 0 else "SHORT"
            rows.append({"time": now, "symbol": sym, "side": side, "qty": pos["qty"], "entry": round(pos["entry"], 4),
                         "price": round(px, 4), "unrealized_usd": round(pnl, 2),
                         "unrealized_pct": round(100 * pos["side"] * (px / pos["entry"] - 1), 3),
                         "source": pos.get("source", "news"), "realized_today_usd": "", "total_usd": ""})
            parts.append(f"{sym} {side} {pos['qty']} @{pos['entry']:.2f} now {px:.2f} {pnl:+,.0f}")
        realized = self.state.get("realized_today", 0.0)
        rows.append({"time": now, "symbol": "TOTAL", "side": "", "qty": len(rows), "entry": "", "price": "",
                     "unrealized_usd": round(unreal, 2), "unrealized_pct": "", "source": "",
                     "realized_today_usd": round(realized, 2), "total_usd": round(unreal + realized, 2)})
        new = not PNL_CSV.exists()
        with PNL_CSV.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        log.info(f"P&L: {' | '.join(parts) or 'no open positions'} | unrealized {unreal:+,.2f} | "
                 f"realized today {realized:+,.2f} | total {unreal + realized:+,.2f}")

    def cycle(self):
        now = self.now()
        today = now.date().isoformat()
        if self.state["day"] != today:
            cutoff = (now - dt.timedelta(days=2)).isoformat()
            self.state.update(day=today, traded_today=[], scan_pos=0, realized_today=0.0,
                              done={k: v for k, v in self.state["done"].items() if v >= cutoff})
        sess = self.session()
        if sess == "closed":
            return sess
        self.reconcile(startup=False)                 # catch any position IBKR has that memory doesn't (or vice versa)
        for sug in read_suggestions(SUGGESTIONS, set(self.state["done"])):
            self.state["done"][sug["id"]] = now.isoformat()
            self.state["pending"].append(sug)
            log.info("new suggestion: %s %s (%s) | %s", sug["action"], sug["ticker"], sug.get("kind"), sug.get("headline", "")[:80])
        self.manage_exits(sess)
        keep = []
        for sug in self.state["pending"]:
            if now >= dt.datetime.fromisoformat(sug["expires"]):
                self.decision(sug, "expired", why=(sug.get("waiting_on") or "pattern never confirmed")
                              if sug.get("kind") != "exit" else "")
                continue
            if not self.handle(sug, sess):
                keep.append(sug)
        self.state["pending"] = keep
        if self.reversion():
            self.scan_reversion(sess)
        else:
            self.scan_patterns(sess)
        self.save()
        try:
            self.pnl_snapshot()
        except Exception as e:                       # reporting must never disturb trading
            log.error("P&L snapshot failed: %s", e)
        self.last_px = {}
        return sess

    def run(self):
        first = True
        while True:
            try:
                self.connect()
                if first:
                    self.reconcile()
                    first = False
                    log.info("reading %s every %ds", SUGGESTIONS.name, POLL_SEC)
                    ok, why = self.live("SPY")
                    log.info("real-time prices: %s", "YES" if ok else
                             f"NO ({why}) -- no new trades until IBKR sends real-time prices; open positions are still managed")
                started = time.time()
                if self.cycle() == "closed":
                    self.sleep(300)
                else:
                    self.sleep(max(1, POLL_SEC - (time.time() - started)))
            except (ConnectionError, OSError, TimeoutError) as e:
                log.error("connection problem: %s; retrying in 60s", e)
                try:
                    self.ib.disconnect()
                except Exception:
                    pass
                time.sleep(60)
            except SystemExit:
                raise
            except Exception:   # any other surprise: never let it stop the bot with positions unwatched
                log.exception("unexpected error -- the bot keeps running, rechecks IBKR and retries in 30s")
                try:
                    self.save()
                except Exception:
                    pass
                first = True       # redo the startup check against IBKR
                time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4002)
    ap.add_argument("--client-id", type=int, default=23)
    ap.add_argument("--trade", action="store_true", help="place paper orders (default: dry run)")
    ap.add_argument("--strategy", choices=["momentum", "reversion"], default="momentum",
                    help="momentum: news + breakout patterns (default). reversion: fade calm stretches from VWAP")
    ap.add_argument("--pattern-slots", type=int, default=1,
                    help="max positions opened on the pattern alone, without news (0 = off; news keeps priority)")
    args = ap.parse_args()
    args.pattern_slots = max(0, min(args.pattern_slots, MAX_OPEN))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(paths.logfile("pattern_trader.log"), encoding="utf-8")])
    try:
        PatternTrader(args).run()
    except KeyboardInterrupt:
        log.info("stopped by user")


if __name__ == "__main__":
    main()
