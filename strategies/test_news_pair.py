"""Offline tests for news_suggester.py (Bot 1) and pattern_trader.py (Bot 2), separately and end to end.

    python -m pytest strategies/test_news_pair.py -q
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import news_filter as N  # noqa: E402
import news_suggester as S  # noqa: E402
import pattern_trader as P  # noqa: E402

NY = S.NY
T0 = dt.datetime(2026, 12, 8, 11, 0, tzinfo=NY)   # Tuesday 11:00 ET


@pytest.fixture(autouse=True)
def tmp_files(tmp_path, monkeypatch):
    sug = tmp_path / "suggestions.jsonl"
    monkeypatch.setattr(S, "SUGGESTIONS", sug)
    monkeypatch.setattr(P, "SUGGESTIONS", sug)
    for mod, names in ((S, ("STATE", "RATINGS")), (P, ("STATE", "TRADES_CSV", "DECISIONS", "PNL_CSV", "ORDERS", "RATINGS"))):
        for n in names:
            monkeypatch.setattr(mod, n, tmp_path / getattr(mod, n).name)
    return tmp_path


# ---------------------------------------------------------------- Bot 1: suggester
class FakeSuggester(S.Suggester):
    def __init__(self, holdings=None):
        super().__init__(SimpleNamespace(llm="openrouter", check_minutes=1))
        self.api_key, self.clock, self.hold, self.news = "k", T0, dict(holdings or {}), []
        self.requested = []

    def now(self):
        return self.clock

    def sleep(self, s):
        pass

    def session_open(self):
        return True

    def holdings(self):
        return dict(self.hold)

    def ticker_news(self, symbols, since, tag):
        self.requested.append((tag, tuple(symbols)))
        return [h for h in self.news if h["sym"] in symbols and h["tag"] == tag]

    def broadtape_news(self):
        return [h for h in self.news if h["tag"] == "top news"]

    def ticker_exists(self, sym):
        return sym != "FAKEX"

    def bars(self, sym):                       # flat $100 for two hours unless a test sets its own
        if sym in getattr(self, "price_bars", {}):
            return self.price_bars[sym]
        return [(self.clock - dt.timedelta(minutes=120 - i), 100.1, 99.9, 100.0, 1000) for i in range(120)]

    def add(self, tag, sym, text, minutes_ago=1, key=None):
        self.news.append({"key": key or text, "time": (self.clock - dt.timedelta(minutes=minutes_ago)).astimezone(dt.timezone.utc),
                          "source": f"{tag} {sym}", "text": text, "sym": sym, "tag": tag})


def llm(monkeypatch, *answers, limits=None):
    """Rating answers in order; entry-limit answers from `limits` (default: worth it, limit +0.5%)."""
    calls, q, lq = [], list(answers), list(limits or [])
    def fake(system, user, parse, provider, key, **kw):
        if system == S.LIMIT_SYSTEM:
            calls.append(("limit", user))
            a = lq.pop(0) if lq else {"still_worth_it": True, "entry_limit": 100.5, "reason": "room left"}
        else:
            calls.append(user)
            a = q.pop(0)
        if isinstance(a, Exception):
            raise a
        return a, "fake-model", []
    monkeypatch.setattr(N, "ask_llm", fake)
    return calls


def item(i, ticker, direction="up", impact="high", conf=0.8):
    return {"id": i, "ticker": ticker, "direction": direction, "impact": impact, "confidence": conf, "reason": "r"}


def test_make_suggestion_rules():
    h = {"NVDA": 500, "TSLA": -100}
    assert S.make_suggestion(item(0, "AMD"), {}, T0)["action"] == "BUY"
    assert S.make_suggestion(item(0, "AMD", "down"), {}, T0)["action"] == "SELL"
    assert S.make_suggestion(item(0, "AMD", impact="medium"), {}, T0) is None
    assert S.make_suggestion(item(0, "AMD", conf=0.6), {}, T0) is None
    e = S.make_suggestion(item(0, "NVDA", "down", "medium", 0.65), h, T0)
    assert e["action"] == "SELL" and e["kind"] == "exit"
    assert S.make_suggestion(item(0, "TSLA", "up", "high", 0.9), h, T0)["action"] == "BUY"   # cover the short
    assert S.make_suggestion(item(0, "NVDA", "up"), h, T0) is None        # already long, good news: nothing to do
    for bad in ("SPY", "QQQ", None, "not a ticker", 42):
        assert S.make_suggestion(item(0, bad), {}, T0) is None
    s = S.make_suggestion(item(0, "$crwd"), {}, T0)
    assert s["ticker"] == "CRWD" and s["expires"] == (T0 + dt.timedelta(minutes=30)).isoformat(timespec="seconds")


def test_suggester_watches_holdings_watchlist_and_market(monkeypatch, tmp_files):
    # headlines reach the LLM in this order: held stocks, watchlist, market feeds, top news
    calls = llm(monkeypatch, [item(0, "NVDA", "down", "medium", 0.7), item(1, None, "down"), item(2, "ORCL")])
    b = FakeSuggester(holdings={"NVDA": 1000, "VOO": 50, "QQQ": 10})
    b.add("top news", "-", "Oracle wins $20B cloud contract")
    b.add("held", "NVDA", "NVIDIA faces new export curbs")
    b.add("market feed", "SPY", "Fed's Powell signals more hikes")
    made = b.cycle()
    tags = dict(b.requested)
    assert set(tags["held"]) == {"NVDA", "VOO"} and "NVDA" not in tags["watchlist"] and "QQQ" not in tags["held"]
    assert "SPY" in tags["market feed"] and "NVDA LONG 1000" in calls[0] and "[top news -]" in calls[0]
    assert [(m["action"], m["ticker"], m["kind"]) for m in made] == [("SELL", "NVDA", "exit"), ("BUY", "ORCL", "entry")]
    lines = [json.loads(x) for x in (tmp_files / "suggestions.jsonl").read_text().splitlines()]
    assert lines[0]["headline"] == "NVIDIA faces new export curbs" and lines[0]["source"] == "held NVDA"
    assert lines[1]["headline"] == "Oracle wins $20B cloud contract" and lines[1]["source"] == "top news -"
    assert len((tmp_files / "suggester_ratings.jsonl").read_text().splitlines()) == 3


def test_suggester_only_new_fresh_unique_news(monkeypatch):
    calls = llm(monkeypatch, [item(0, "AMD")])
    b = FakeSuggester()
    b.add("watchlist", "AMD", "AMD beats estimates", key="k1")
    b.add("market feed", "SMH", "AMD beats estimates!", key="k2")          # same story via another feed
    b.add("watchlist", "AMD", "Old AMD story", minutes_ago=40, key="k3")
    b.cycle()
    ratings = [c for c in calls if isinstance(c, str)]
    assert len(ratings) == 1 and ratings[0].count("AMD beats estimates") == 1 and "Old AMD story" not in ratings[0]
    b.clock += dt.timedelta(minutes=1)
    n = len(calls)
    assert b.cycle() == [] and len(calls) == n                              # nothing new: no AI call


def test_suggester_unknown_ticker_llm_failure_and_cap(monkeypatch):
    calls = llm(monkeypatch, [item(0, "FAKEX")], RuntimeError("503 busy"))
    b = FakeSuggester()
    b.add("top news", "-", "Mystery company soars", key="a")
    assert b.cycle() == []
    b.clock += dt.timedelta(minutes=1); b.add("top news", "-", "Another", key="b")
    assert b.cycle() == [] and len(calls) == 2
    b.state["llm_calls"] = S.MAX_LLM_CALLS_PER_DAY
    b.clock += dt.timedelta(minutes=1); b.add("top news", "-", "Third", key="c")
    assert b.cycle() == [] and len(calls) == 2


# ---------------------------------------------------------------- Bot 2: pattern trader
def make_bars(end, n=120, start_px=100.0, drift=0.0, base_vol=1000, recent_vol=3000):
    """1-minute bars ending at `end`; last 15 bars move by `drift` per bar with `recent_vol` volume."""
    out, px = [], start_px
    for i in range(n):
        t = end - dt.timedelta(minutes=n - i)
        recent = i >= n - 15
        px = px * (1 + drift) if recent else px
        out.append((t, px * 1.001, px * 0.999, px, recent_vol if recent else base_vol))
    return out


class FakeTrader(P.PatternTrader):
    def __init__(self, trade=True, sess="rth", slots=0):
        super().__init__(SimpleNamespace(trade=trade, pattern_slots=slots))
        self.clock, self.sess, self.px, self.barsets = T0, sess, {}, {}
        self.broker, self.orders, self.working, self.cancelled, self.limits = {}, [], [], [], []
        self.partial = {}

    def now(self):
        return self.clock

    def sleep(self, s):
        pass

    def session(self):
        return self.sess

    def bars(self, sym):
        return self.barsets.get(sym, [])

    def quote(self, sym):
        p = self.px.get(sym, 100.0)
        return p - 0.01, p + 0.01, p

    def outside_fill(self, sym, action, since):
        return getattr(self, "outside", (None, 0))

    def live(self, sym):
        return (False, "delayed prices") if sym in getattr(self, "delayed", ()) else (True, "")

    def net_liq(self):
        return 1_000_000.0

    def broker_positions(self):
        return dict(self.broker)

    def open_orders(self):
        return list(self.working)

    def cancel(self, t):
        self.cancelled.append(t)

    def place(self, sym, side, qty, sess, limit=None, purpose=""):
        if limit:
            self.limits.append((sym, side, limit))
        self.orders.append((sym, side, qty, sess))
        p = self.px.get(sym, 100.0)
        if limit and ((side == "BUY" and p > limit) or (side == "SELL" and p < limit)):
            return None                                     # a limit order beyond the market doesn't fill
        filled = min(qty, self.partial.pop(sym, qty))       # tests can force a partial fill
        q, c = self.broker.get(sym, (0, 0.0))
        q += filled if side == "BUY" else -filled
        if q:
            self.broker[sym] = (q, c or p)
        else:
            self.broker.pop(sym, None)
        return filled, p


def write_sug(tmp, ticker, action="BUY", kind="entry", created=T0, sid=None):
    s = {"id": sid or f"{ticker}{action}{created:%H%M}", "created": created.isoformat(), "ticker": ticker,
         "action": action, "kind": kind, "expires": (created + dt.timedelta(minutes=30)).isoformat(),
         "headline": f"news about {ticker}", "reason": "r", "confidence": 0.8, "impact": "high"}
    with (tmp / "suggestions.jsonl").open("a") as f:
        f.write(json.dumps(s) + "\n")
    return s


def test_momentum_rules():
    start = P.session_start(T0)
    assert start == T0.replace(hour=4, minute=0) and P.session_start(T0.replace(hour=22)).hour == 21
    assert P.session_start(T0.replace(hour=2)).day == T0.day - 1
    up = make_bars(T0, drift=0.001)
    assert P.momentum_confirms(up, "BUY", start)[0] and not P.momentum_confirms(up, "SELL", start)[0]
    down = make_bars(T0, drift=-0.001)
    assert P.momentum_confirms(down, "SELL", start)[0]
    ok, d = P.momentum_confirms(make_bars(T0, drift=0.001, recent_vol=1000), "BUY", start)
    assert not ok and "volume" in d["why"]
    ok, d = P.momentum_confirms(make_bars(T0, n=40, drift=0.001), "BUY", start)
    assert not ok and "bars" in d["why"]


def test_waits_for_pattern_then_enters(tmp_files):
    b = FakeTrader()
    write_sug(tmp_files, "ORCL")
    b.barsets["ORCL"] = make_bars(T0, drift=0.0)              # flat: not confirmed yet
    b.cycle()
    assert b.orders == [] and len(b.state["pending"]) == 1
    b.clock += dt.timedelta(minutes=5)
    b.barsets["ORCL"] = make_bars(b.clock, drift=0.001)       # now rising on volume
    b.cycle()
    assert b.orders == [("ORCL", "BUY", 1000, "rth")] and b.state["pending"] == []
    d = [json.loads(x) for x in (tmp_files / "pattern_decisions.jsonl").read_text().splitlines()]
    assert d[-1]["outcome"] == "entered" and d[-1]["pattern"]["rel_volume"] >= 1.5


def test_expires_unconfirmed(tmp_files):
    b = FakeTrader()
    write_sug(tmp_files, "AMD")
    b.barsets["AMD"] = make_bars(T0, drift=-0.001)            # falling: a BUY never confirms
    b.cycle()
    b.clock += dt.timedelta(minutes=31); b.barsets["AMD"] = make_bars(b.clock, drift=-0.001); b.cycle()
    d = [json.loads(x) for x in (tmp_files / "pattern_decisions.jsonl").read_text().splitlines()]
    assert b.orders == [] and d[-1]["outcome"] == "expired" and b.state["pending"] == []


def test_exit_suggestion_closes_now_without_pattern(tmp_files):
    b = FakeTrader()
    b.broker["NVDA"] = (1000, 180.0)
    b.state["open"]["NVDA"] = {"side": 1, "qty": 1000, "entry": 180.0, "opened": T0.isoformat(), "mode": "trade"}
    b.px["NVDA"] = 178.0
    write_sug(tmp_files, "NVDA", "SELL", "exit")
    b.cycle()
    assert b.orders == [("NVDA", "SELL", 1000, "rth")] and "NVDA" not in b.state["open"]
    row = list(csv.DictReader(open(tmp_files / "pattern_trades_log.csv")))[0]
    assert row["exit_reason"] == "news exit" and float(row["pnl_usd"]) < 0


def test_exit_suggestion_with_nothing_held_is_dropped(tmp_files):
    b = FakeTrader()
    write_sug(tmp_files, "NVDA", "SELL", "exit")
    b.cycle()
    assert b.orders == [] and b.state["pending"] == []


def test_short_entry_limits_and_stops(tmp_files):
    b = FakeTrader()
    for t in ("A", "B", "C", "D"):
        write_sug(tmp_files, t, "SELL")
        b.barsets[t] = make_bars(T0, drift=-0.001)
    b.cycle()
    assert [o[:2] for o in b.orders] == [("A", "SELL"), ("B", "SELL"), ("C", "SELL")]   # MAX_OPEN = 3
    assert [s["ticker"] for s in b.state["pending"]] == ["D"]                          # waits for a free slot
    b.px["A"] = 102.5                                                                   # short stopped out
    b.clock += dt.timedelta(minutes=1); b.barsets["D"] = make_bars(b.clock, drift=-0.001); b.cycle()
    assert ("A", "BUY", 1000, "rth") in b.orders and ("D", "SELL", 1000, "rth") in b.orders
    write_sug(tmp_files, "A", "SELL", created=b.clock, sid="again")
    b.clock += dt.timedelta(minutes=1); b.barsets["A"] = make_bars(b.clock, drift=-0.001); b.cycle()
    assert sum(1 for o in b.orders if o[0] == "A" and o[1] == "SELL") == 1             # once per stock per day


def test_never_qqq_and_no_entry_near_break(tmp_files):
    b = FakeTrader()
    write_sug(tmp_files, "QQQ")
    b.clock = T0.replace(hour=19, minute=52)
    write_sug(tmp_files, "ARM", created=b.clock)
    b.barsets["ARM"] = make_bars(b.clock, drift=0.001)
    b.cycle()
    assert b.orders == [] and [s["ticker"] for s in b.state["pending"]] == ["ARM"]


def test_startup_reconcile(tmp_files, caplog):
    write_sug(tmp_files, "ORCL")
    b = FakeTrader()
    b.broker = {"ORCL": (300, 150.0), "NVDA": (-50, 180.0), "SPY": (10, 600.0)}
    b.state["open"]["MU"] = {"side": 1, "qty": 10, "entry": 90.0, "opened": T0.isoformat(), "mode": "trade"}
    mine, other = object(), object()
    b.working = [("ORCL", "LMT", "pattern_trader", mine), ("QQQ", "MOC", "intraday_momentum", other)]
    b.reconcile()
    assert set(b.state["open"]) == {"ORCL", "NVDA"}            # ORCL recently suggested, NVDA on the watchlist
    assert "MU" not in b.state["open"] and b.cancelled == [mine] and "SPY +10" in caplog.text


def test_dry_run_tracks_hypothetical_trades(tmp_files):
    b = FakeTrader(trade=False)
    write_sug(tmp_files, "CRWD")
    b.barsets["CRWD"] = make_bars(T0, drift=0.001)
    b.cycle()
    assert b.orders == [] and b.state["open"]["CRWD"]["mode"] == "dry-run"
    b.px["CRWD"] = 104.5
    b.clock += dt.timedelta(minutes=1); b.cycle()
    row = list(csv.DictReader(open(tmp_files / "pattern_trades_log.csv")))[0]
    assert row["exit_reason"] == "target" and row["mode"] == "dry-run"


# ---------------------------------------------------------------- end to end
def test_headline_to_trade(monkeypatch, tmp_files):
    llm(monkeypatch, [item(0, "AVGO")], limits=[{"still_worth_it": True, "entry_limit": 101.0, "reason": "1% room"}])
    s = FakeSuggester()
    s.add("top news", "-", "Broadcom announces $50B buyback")
    s.cycle()
    t = FakeTrader()
    t.barsets["AVGO"] = make_bars(T0, drift=0.001)
    t.cycle()
    assert t.orders == [("AVGO", "BUY", 1000, "rth")] and t.limits == [("AVGO", "BUY", 101.0)]
    t.clock += dt.timedelta(minutes=1); t.cycle()
    assert len(t.orders) == 1                                  # the same suggestion is never used twice


# ---------------------------------------------------------------- pattern-only trading
def test_stricter_pattern_for_solo_trades():
    start = P.session_start(T0)
    news_ok = make_bars(T0, drift=0.0001, recent_vol=1600)       # +0.15% on 1.6x volume: enough for news
    assert P.momentum_confirms(news_ok, "BUY", start)[0]
    ok, d = P.momentum_confirms(news_ok, "BUY", start, P.SOLO_VOLUME_MULT, P.SOLO_MIN_MOVE)
    assert not ok and "volume" in d["why"] and "too small" in d["why"]
    strong = make_bars(T0, drift=0.0005, recent_vol=2500)         # +0.75% on 2.5x volume
    assert P.momentum_confirms(strong, "BUY", start, P.SOLO_VOLUME_MULT, P.SOLO_MIN_MOVE)[0]
    weak_short = make_bars(T0, drift=-0.0001, recent_vol=2500)
    assert not P.momentum_confirms(weak_short, "SELL", start, P.SOLO_VOLUME_MULT, P.SOLO_MIN_MOVE)[0]


def test_pattern_only_trade_uses_one_slot(tmp_files):
    b = FakeTrader(slots=1)
    for sym in ("AAPL", "MSFT", "NVDA"):
        b.barsets[sym] = make_bars(T0, drift=-0.0005, recent_vol=2500)    # strong down moves
    b.cycle()
    assert b.orders == [("AAPL", "SELL", 1000, "rth")] and b.state["open"]["AAPL"]["source"] == "pattern-only"
    b.clock += dt.timedelta(minutes=1)
    for sym in ("MSFT", "NVDA"):
        b.barsets[sym] = make_bars(b.clock, drift=-0.0005, recent_vol=2500)
    b.cycle()
    assert len(b.orders) == 1                                              # only 1 pattern-only slot
    d = [json.loads(x) for x in (tmp_files / "pattern_decisions.jsonl").read_text().splitlines()]
    assert d[0]["kind"] == "pattern-only" and d[0]["outcome"] == "entered"


def test_pattern_only_off_by_default_and_scan_rotates(tmp_files, monkeypatch):
    off = FakeTrader(slots=0)
    off.barsets["AAPL"] = make_bars(T0, drift=0.0005, recent_vol=2500)
    off.cycle()
    assert off.orders == []
    seen = []
    on = FakeTrader(slots=1)
    monkeypatch.setattr(on, "bars", lambda sym: seen.append(sym) or make_bars(on.clock))   # data, but no signal
    on.cycle(); on.clock += dt.timedelta(minutes=1); on.cycle(); on.clock += dt.timedelta(minutes=1); on.cycle()
    wl = list(P.load_watchlist())
    assert seen == (wl * 2)[:3 * P.SCAN_PER_MIN]                           # 7 a minute, in rotation


def test_news_bumps_pattern_only_trade(tmp_files):
    b = FakeTrader(slots=3)                                                # let pattern-only fill everything
    for sym in P.load_watchlist():
        b.barsets[sym] = make_bars(T0, drift=0.0005, recent_vol=2500)
    for _ in range(3):
        b.cycle(); b.clock += dt.timedelta(minutes=1)
        for sym in P.load_watchlist():
            b.barsets[sym] = make_bars(b.clock, drift=0.0005, recent_vol=2500)
    assert len(b.state["open"]) == 3 and len(b.solo_positions()) == 3
    oldest = min(b.state["open"], key=lambda s_: b.state["open"][s_]["opened"])
    write_sug(tmp_files, "ORCL", created=b.clock)
    b.barsets["ORCL"] = make_bars(b.clock, drift=0.001)
    b.cycle()
    assert "ORCL" in b.state["open"] and b.state["open"]["ORCL"]["source"] == "news" and oldest not in b.state["open"]
    rows = list(csv.DictReader(open(tmp_files / "pattern_trades_log.csv")))
    assert rows[0]["symbol"] == oldest and rows[0]["exit_reason"] == "bumped for news" and rows[0]["source"] == "pattern-only"


def test_news_still_waits_when_slots_hold_only_news_trades(tmp_files):
    b = FakeTrader(slots=1)
    for t in ("A", "B", "C", "D"):
        write_sug(tmp_files, t)
        b.barsets[t] = make_bars(T0, drift=0.001)
    b.cycle()
    assert len(b.state["open"]) == 3 and [s["ticker"] for s in b.state["pending"]] == ["D"]
    assert b.solo_positions() == []                                        # full of news trades: pattern-only can't enter


# ---------------------------------------------------------------- IBKR data outages
class TimeoutIB:
    """Fake ib for the real ticker_news(): every news request times out (returns None)."""
    def __init__(self):
        self.calls = 0

    def reqHistoricalNews(self, *a, **k):
        self.calls += 1
        assert k.get("timeout") == S.NEWS_TIMEOUT_SEC
        return None

    def sleep(self, s):
        pass


def test_suggester_stops_asking_when_ibkr_news_times_out(caplog):
    b = S.Suggester(SimpleNamespace(llm="openrouter", check_minutes=1))
    b.ib, b.codes = TimeoutIB(), "BRFG"
    b.contracts = {s: SimpleNamespace(conId=i + 1) for i, s in enumerate(["AAPL", "MSFT", "NVDA", "AMD", "SPY"])}
    b.now = lambda: T0
    out = b.ticker_news(["AAPL", "MSFT", "NVDA", "AMD"], T0, "watchlist") + b.ticker_news(["SPY"], T0, "market feed")
    assert out == [] and b.ib.calls == S.MAX_TIMEOUTS                 # stopped after 2 timeouts, not 5
    assert caplog.text.count("not answering news requests") == 1


def test_pattern_scan_pauses_without_bars(tmp_files, monkeypatch, caplog):
    import logging
    caplog.set_level(logging.INFO)
    b = FakeTrader(slots=1)
    asked = []
    monkeypatch.setattr(b, "bars", lambda sym: asked.append(sym) or [])
    b.cycle()
    assert len(asked) == 1 and "pattern checks pause" in caplog.text        # one empty answer: stop this minute
    monkeypatch.setattr(b, "bars", lambda sym: asked.append(sym) or make_bars(b.clock))
    b.clock += dt.timedelta(minutes=1); b.cycle()
    assert "answering again" in caplog.text
    wl = list(P.load_watchlist())
    assert asked == [wl[0]] + wl[1:1 + P.SCAN_PER_MIN]                     # the stock that failed isn't skipped forever


def test_check_interval_widens_the_freshness_window():
    assert S.Suggester(SimpleNamespace(llm="openrouter", check_minutes=5)).fresh_min == 10
    b = S.Suggester(SimpleNamespace(llm="openrouter", check_minutes=15))
    assert b.every == 15 and b.fresh_min == 30          # never miss news between two checks
    assert S.Suggester(SimpleNamespace(llm="openrouter")).every == S.CHECK_MINUTES == 5


# ---------------------------------------------------------------- IBKR returns Decimal prices
def test_decimal_fill_prices_do_not_crash(tmp_files, monkeypatch):
    from decimal import Decimal
    import numpy as np
    b = FakeTrader(slots=1)
    real_place = b.place
    def decimal_place(*a, **k):
        q, p = real_place(*a, **k)
        return q, Decimal(str(p)) + Decimal("0.151322")
    monkeypatch.setattr(b, "place", decimal_place)
    monkeypatch.setattr(b, "broker_positions", lambda: {k: (q, Decimal(str(c))) for k, (q, c) in b.broker.items()})
    b.barsets["AAPL"] = make_bars(T0, drift=-0.0005, recent_vol=2500)
    b.cycle()                                                   # the exact path that crashed: pattern-only short
    saved = json.loads((tmp_files / "pattern_trader_state.json").read_text())
    assert saved["open"]["AAPL"]["entry"] == 100.151322 and isinstance(b.state["open"]["AAPL"]["entry"], float)
    d = json.loads((tmp_files / "pattern_decisions.jsonl").read_text().splitlines()[0])
    assert d["outcome"] == "entered" and d["price"] == 100.151322
    b.px["AAPL"] = 103.0                                        # short stopped out: P&L maths with the converted price
    b.clock += dt.timedelta(minutes=1); b.cycle()
    row = list(csv.DictReader(open(tmp_files / "pattern_trades_log.csv")))[0]
    assert row["exit_reason"] == "stop" and float(row["pnl_usd"]) < 0
    import paths
    assert json.loads(paths.to_json({"a": Decimal("1.5"), "b": np.float64(2.5), "c": np.int64(3), "d": T0})) == \
        {"a": 1.5, "b": 2.5, "c": 3.0, "d": str(T0)}


# ---------------------------------------------------------------- AI entry limit
def test_entry_suggestion_carries_ai_limit_and_prices(monkeypatch, tmp_files):
    calls = llm(monkeypatch, [item(0, "AMD")], limits=[{"still_worth_it": True, "entry_limit": 101.2, "reason": "1% room"}])
    b = FakeSuggester()
    news_t = T0 - dt.timedelta(minutes=3)
    b.price_bars = {"AMD": [(T0 - dt.timedelta(minutes=120 - i), 100.1 + (i >= 118), 99.9, 100.0 + (i >= 118), 500)
                            for i in range(120)]}                      # jumped from 100 to 101 after the news
    b.add("watchlist", "AMD", "AMD wins Microsoft AI chip deal", minutes_ago=3)
    made = b.cycle()
    s_ = made[0]
    assert s_["entry_limit"] == 101.2 and s_["price_now"] == 101.0 and s_["price_at_news"] == 100.0
    assert s_["move_since_news_pct"] == 1.0 and s_["limit_reason"] == "1% room"
    limit_prompt = [c for c in calls if isinstance(c, tuple)][0][1]
    assert '"price_now": 101.0' in limit_prompt and "BUY AMD" in limit_prompt and news_t.strftime("%H:%M") in limit_prompt
    assert b.state["llm_calls"] == 2                                       # both calls count toward the cap


@pytest.mark.parametrize("answer,why", [
    ({"still_worth_it": False, "entry_limit": None, "reason": "already up 6%"}, "priced in"),
    ({"still_worth_it": True, "entry_limit": 120.0, "reason": "moon"}, "rejected"),       # 20% above price
    ({"still_worth_it": True, "entry_limit": 95.0, "reason": "dip"}, "rejected"),         # BUY below price
    (RuntimeError("503 busy"), "failed"),
])
def test_bad_or_negative_limit_drops_suggestion(monkeypatch, tmp_files, caplog, answer, why):
    import logging
    caplog.set_level(logging.INFO)
    llm(monkeypatch, [item(0, "NVDA")], limits=[answer])
    b = FakeSuggester()
    b.add("watchlist", "NVDA", "NVIDIA news")
    assert b.cycle() == [] and not (tmp_files / "suggestions.jsonl").exists() and why in caplog.text


def test_no_price_data_drops_entry_but_exit_needs_no_limit(monkeypatch, tmp_files):
    calls = llm(monkeypatch, [item(0, "NVDA", "down", "medium", 0.7), item(1, "AMD")])
    b = FakeSuggester(holdings={"NVDA": 100})
    b.price_bars = {"AMD": [], "NVDA": []}
    b.add("held", "NVDA", "NVIDIA export curbs", key="1")
    b.add("watchlist", "AMD", "AMD news", key="2")
    made = b.cycle()
    assert [(m["ticker"], m["kind"]) for m in made] == [("NVDA", "exit")] and "entry_limit" not in made[0]
    assert not [c for c in calls if isinstance(c, tuple)]                  # no limit call without prices


def test_limit_checks_and_parsing():
    assert S.check_limit("BUY", 101.0, 100.0) is None and S.check_limit("SELL", 99.0, 100.0) is None
    assert S.check_limit("BUY", 106.0, 100.0) and S.check_limit("SELL", 94.0, 100.0)
    assert S.check_limit("BUY", 99.0, 100.0) and S.check_limit("SELL", 101.0, 100.0)
    assert S.parse_limit('{"still_worth_it": true, "entry_limit": "101.5", "reason": "x"}')["entry_limit"] == 101.5
    with pytest.raises(ValueError):
        S.parse_limit('{"still_worth_it": true}')
    assert S.parse_limit('{"still_worth_it": false}')["still_worth_it"] is False



def write_limited(tmp, ticker, action, limit):
    s_ = write_sug(tmp, ticker, action)
    lines = (tmp / "suggestions.jsonl").read_text().splitlines()
    s_["entry_limit"] = limit
    lines[-1] = json.dumps(s_)
    (tmp / "suggestions.jsonl").write_text("\n".join(lines) + "\n")


def test_trader_waits_while_price_is_beyond_ai_limit(tmp_files, caplog):
    import logging
    caplog.set_level(logging.INFO)
    b = FakeTrader()
    write_limited(tmp_files, "ORCL", "BUY", 101.0)
    b.px["ORCL"] = 103.0                                        # ran past the AI's limit
    b.barsets["ORCL"] = make_bars(T0, drift=0.001)
    b.cycle()
    assert b.orders == [] and "beyond the AI limit" in caplog.text and len(b.state["pending"]) == 1
    b.px["ORCL"] = 100.8                                        # came back under the limit, pattern still up
    b.clock += dt.timedelta(minutes=1); b.barsets["ORCL"] = make_bars(b.clock, drift=0.001); b.cycle()
    assert b.orders == [("ORCL", "BUY", 992, "rth")] and b.limits == [("ORCL", "BUY", 101.0)]   # 10% of $1M at $100.80
    d = json.loads((tmp_files / "pattern_decisions.jsonl").read_text().splitlines()[-1])
    assert d["outcome"] == "entered" and d["entry_limit"] == 101.0


def test_short_limit_and_unfilled_limit_keeps_waiting(tmp_files):
    b = FakeTrader()
    write_limited(tmp_files, "AMD", "SELL", 99.5)
    b.px["AMD"] = 99.0                                          # already below the lowest price the AI would short at
    b.barsets["AMD"] = make_bars(T0, drift=-0.001)
    b.cycle()
    assert b.orders == [] and len(b.state["pending"]) == 1
    b.px["AMD"] = 99.8
    b.clock += dt.timedelta(minutes=1); b.barsets["AMD"] = make_bars(b.clock, drift=-0.001); b.cycle()
    assert b.limits == [("AMD", "SELL", 99.5)] and "AMD" in b.state["open"]


def test_old_suggestion_without_limit_still_works(tmp_files):
    b = FakeTrader()
    write_sug(tmp_files, "MU")
    b.barsets["MU"] = make_bars(T0, drift=0.001)
    b.cycle()
    assert b.orders == [("MU", "BUY", 1000, "rth")] and b.limits == []



# ---------------------------------------------------------------- P&L after every run
def test_pnl_logged_every_run(tmp_files, caplog):
    import logging
    caplog.set_level(logging.INFO)
    b = FakeTrader()
    b.cycle()
    assert "P&L: no open positions | unrealized +0.00 | realized today +0.00" in caplog.text
    write_sug(tmp_files, "ORCL"); write_sug(tmp_files, "AMD", "SELL")
    b.barsets["ORCL"] = make_bars(T0, drift=0.001); b.barsets["AMD"] = make_bars(T0, drift=-0.001)
    b.clock += dt.timedelta(minutes=1); b.cycle()
    b.px.update(ORCL=101.0, AMD=99.0)                           # both trades +1%
    b.clock += dt.timedelta(minutes=1); b.cycle()
    rows = list(csv.DictReader(open(tmp_files / "pnl_log.csv")))
    last = [r for r in rows if r["time"] == rows[-1]["time"]]
    assert [(r["symbol"], r["side"], r["unrealized_usd"]) for r in last] == \
        [("AMD", "SHORT", "1000.0"), ("ORCL", "LONG", "1000.0"), ("TOTAL", "", "2000.0")]
    assert last[-1]["total_usd"] == "2000.0" and "ORCL LONG 1000 @100.00 now 101.00 +1,000" in caplog.text
    b.px["ORCL"] = 104.5                                        # ORCL hits its target: realized +4,500
    b.clock += dt.timedelta(minutes=1); b.cycle()
    tot = list(csv.DictReader(open(tmp_files / "pnl_log.csv")))[-1]
    assert tot["symbol"] == "TOTAL" and tot["realized_today_usd"] == "4500.0" and tot["unrealized_usd"] == "1000.0"
    assert tot["total_usd"] == "5500.0" and b.state["realized_today"] == 4500.0
    b.clock += dt.timedelta(days=1); b.cycle()                  # new day: yesterday's +4,500 is not carried over;
    assert b.state["realized_today"] == 1000.0                  # only AMD, closed today on its 2-hour limit, counts



# ---------------------------------------------------------------- partial fills, order ledger, per-minute sync
def test_partial_entry_fill_is_tracked_with_real_quantity(tmp_files):
    b = FakeTrader(slots=1)
    b.partial["AAPL"] = 100                                     # like FTNT: 100 of the order filled, rest cancelled
    b.barsets["AAPL"] = make_bars(T0, drift=-0.0005, recent_vol=2500)
    b.cycle()
    assert b.broker["AAPL"][0] == -100 and b.state["open"]["AAPL"]["qty"] == 100
    d = json.loads((tmp_files / "pattern_decisions.jsonl").read_text().splitlines()[0])
    assert d["outcome"] == "entered" and d["qty"] == 100


def test_partial_exit_keeps_the_rest_and_retries(tmp_files):
    b = FakeTrader()
    b.broker["NVDA"] = (1000, 100.0)
    b.state["open"]["NVDA"] = {"side": 1, "qty": 1000, "entry": 100.0, "opened": T0.isoformat(), "mode": "trade"}
    b.px["NVDA"] = 97.0                                         # stop
    b.partial["NVDA"] = 400
    b.cycle()
    assert b.broker["NVDA"][0] == 600 and b.state["open"]["NVDA"]["qty"] == 600
    rows = list(csv.DictReader(open(tmp_files / "pattern_trades_log.csv")))
    assert rows[0]["qty"] == "400" and rows[0]["exit_reason"] == "stop (partial)"
    b.clock += dt.timedelta(minutes=1); b.cycle()               # next minute: the rest is sold
    assert "NVDA" not in b.broker and "NVDA" not in b.state["open"]
    rows = list(csv.DictReader(open(tmp_files / "pattern_trades_log.csv")))
    assert [r["qty"] for r in rows] == ["400", "600"]


def test_every_minute_sync_adopts_and_forgets(tmp_files, caplog):
    b = FakeTrader()
    b.cycle()
    b.broker["FTNT"] = (-100, 171.39)                           # appears at IBKR without memory (e.g. a late fill)
    b.px["FTNT"] = 171.5
    b.clock += dt.timedelta(minutes=1); b.cycle()
    assert b.state["open"]["FTNT"]["qty"] == 100 and "sync: adopted SHORT FTNT 100" in caplog.text
    b.broker.pop("FTNT")                                        # closed outside the bot
    b.clock += dt.timedelta(minutes=1); b.cycle()
    assert "FTNT" not in b.state["open"]
    events = [json.loads(x)["event"] for x in (tmp_files / "orders.jsonl").read_text().splitlines()]
    assert events == ["position_adopted", "position_forgotten", "outside_close"]


class LedgerIB:
    """Fake ib for the REAL place(): fills `fill_now` shares at once, never fills the rest, confirms the cancel."""
    def __init__(self, fill_now):
        self.fill_now, self.cancelled = fill_now, False

    def placeOrder(self, contract, order):
        st = SimpleNamespace(status="Submitted", filled=self.fill_now, avgFillPrice=171.39)
        self.trade = SimpleNamespace(order=SimpleNamespace(orderId=348, orderRef=order.orderRef), orderStatus=st,
                                     isDone=lambda: st.status in ("Filled", "Cancelled"))
        if self.fill_now >= order.totalQuantity:
            st.status = "Filled"
        return self.trade

    def cancelOrder(self, order):
        self.trade.orderStatus.status = "Cancelled"

    def sleep(self, s):
        pass


def test_real_place_reports_partial_fill_and_writes_ledger(tmp_files, monkeypatch):
    monkeypatch.setattr(P, "FILL_WAIT_SEC", 0)
    b = P.PatternTrader(SimpleNamespace(trade=True, pattern_slots=1))
    b.ib, b.acct = LedgerIB(fill_now=100), "DU1"
    b.contracts = {"FTNT": SimpleNamespace(conId=1), "ZS": SimpleNamespace(conId=2)}
    b.now = lambda: T0
    b.quote = lambda sym: (171.3, 171.4, 171.35)
    assert b.place("FTNT", "SELL", 582, "ext", purpose="entry pattern-only") == (100, 171.39)
    lines = [json.loads(x) for x in (tmp_files / "orders.jsonl").read_text().splitlines()]
    assert [x["event"] for x in lines] == ["submitted", "cancel_requested", "final"]
    assert lines[0]["qty"] == 582 and lines[0]["order_type"] == "LMT" and lines[0]["purpose"] == "entry pattern-only"
    assert lines[2]["filled"] == 100 and lines[2]["status"] == "Cancelled" and lines[2]["avg_price"] == 171.39
    b.ib = LedgerIB(fill_now=0)
    assert b.place("ZS", "BUY", 377, "ext") is None


def test_fill_and_commission_events_go_to_ledger(tmp_files):
    b = P.PatternTrader(SimpleNamespace(trade=True, pattern_slots=1))
    b.now = lambda: T0
    trade = SimpleNamespace(order=SimpleNamespace(orderId=348, orderRef="pattern_trader"), contract=SimpleNamespace(symbol="FTNT"))
    ex = SimpleNamespace(execId="00025b45.1", side="SLD", shares=100, price=171.39, time=T0, cumQty=100, avgPrice=171.39, exchange="ARCA")
    b.on_fill(trade, SimpleNamespace(execution=ex))
    b.on_commission(trade, None, SimpleNamespace(execId="00025b45.1", commissionAndFees=1.02, currency="USD"))
    other = SimpleNamespace(order=SimpleNamespace(orderId=9, orderRef="intraday_momentum"), contract=SimpleNamespace(symbol="QQQ"))
    b.on_fill(other, SimpleNamespace(execution=ex))             # other bots' fills are not ours to record
    lines = [json.loads(x) for x in (tmp_files / "orders.jsonl").read_text().splitlines()]
    assert [(x["event"], x["symbol"]) for x in lines] == [("fill", "FTNT"), ("commission", "FTNT")]
    assert lines[0]["shares"] == 100.0 and lines[0]["exec_id"] == "00025b45.1" and lines[1]["commission"] == 1.02


def test_no_entries_without_real_time_prices(tmp_files, caplog):
    b = FakeTrader(slots=1)
    b.delayed = {"ORCL", "AAPL"}
    write_sug(tmp_files, "ORCL")
    b.barsets["ORCL"] = make_bars(T0, drift=0.001)               # confirmed, but prices are delayed
    b.barsets["AAPL"] = make_bars(T0, drift=-0.0005, recent_vol=2500)
    with caplog.at_level("WARNING"):
        b.cycle()
    assert b.orders == [] and b.state["open"] == {} and len(b.state["pending"]) == 1
    assert "NOT opening ORCL" in caplog.text and "real-time" in caplog.text
    b.clock += dt.timedelta(minutes=31)                          # still delayed when the suggestion expires
    b.cycle()
    d = [json.loads(x) for x in (tmp_files / "pattern_decisions.jsonl").read_text().splitlines()]
    assert d[-1]["outcome"] == "expired" and "no real-time prices" in d[-1]["why"]


def test_entry_goes_ahead_once_prices_are_real_time(tmp_files):
    b = FakeTrader()
    b.delayed = {"ORCL"}
    write_sug(tmp_files, "ORCL")
    b.barsets["ORCL"] = make_bars(T0, drift=0.001)
    b.cycle()
    assert b.orders == []
    b.delayed = set()
    b.clock += dt.timedelta(minutes=1)
    b.barsets["ORCL"] = make_bars(b.clock, drift=0.001)
    b.cycle()
    assert b.orders == [("ORCL", "BUY", 1000, "rth")] and "ORCL" not in b.blocked


def test_open_positions_still_exit_on_delayed_prices(tmp_files):
    b = FakeTrader()
    b.state["open"]["NVDA"] = {"side": 1, "qty": 10, "entry": 100.0, "opened": T0.isoformat(), "source": "news"}
    b.broker["NVDA"] = (10, 100.0)
    b.delayed = {"NVDA"}
    b.px["NVDA"] = 97.0                                          # past the 2% stop
    b.cycle()
    assert b.orders == [("NVDA", "SELL", 10, "rth")] and "NVDA" not in b.state["open"]


def test_position_closed_by_hand_is_recorded_at_its_fill_price(tmp_files):
    b = FakeTrader()
    b.state["open"]["NVDA"] = {"side": 1, "qty": 10, "entry": 100.0, "opened": T0.isoformat(), "source": "news"}
    b.outside = (103.0, 10)                                     # the user sold 10 @ 103 in TWS; IBKR now shows 0
    b.cycle()
    assert "NVDA" not in b.state["open"] and b.orders == [] and "NVDA" in b.state["traded_today"]
    rows = list(csv.DictReader((tmp_files / "pattern_trades_log.csv").open()))
    assert rows[-1]["exit_reason"] == "closed outside the bot" and float(rows[-1]["pnl_usd"]) == 30.0
    assert b.state["realized_today"] == 30.0
    led = [json.loads(x) for x in (tmp_files / "orders.jsonl").read_text().splitlines()]
    assert [e["event"] for e in led] == ["position_forgotten", "outside_close"] and led[-1]["price"] == 103.0


def test_hand_close_without_a_fill_uses_current_price_and_partial_close(tmp_files):
    b = FakeTrader()
    b.state["open"]["AMD"] = {"side": -1, "qty": 10, "entry": 100.0, "opened": T0.isoformat(), "source": "news"}
    b.broker["AMD"] = (-4, 100.0)                               # 6 of 10 bought back by hand
    b.px["AMD"] = 99.0
    b.cycle()
    assert b.state["open"]["AMD"]["qty"] == 4 and b.orders == []
    rows = list(csv.DictReader((tmp_files / "pattern_trades_log.csv").open()))
    assert rows[-1]["qty"] == "6" and "price approx" in rows[-1]["exit_reason"] and float(rows[-1]["pnl_usd"]) == 6.0
