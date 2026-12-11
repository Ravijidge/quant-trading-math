"""Tests for VWAP mean reversion: the rules (vwap_reversion.py) and the pattern trader's reversion mode."""
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent))
import pattern_trader as P  # noqa: E402
import vwap_reversion as V  # noqa: E402
from test_news_pair import FakeTrader, tmp_files  # noqa: E402,F401

NY = ZoneInfo("America/New_York")
DAY = dt.date(2026, 12, 9)


def t(h, m):
    return dt.datetime.combine(DAY, dt.time(h, m), NY)


def stretched(minutes=90, dip=0.012, vol=1000, dip_vol=None, turn=True, up=False):
    """Calm stock near 100, then a slow slide (or climb) away from VWAP over 15 min, then one bar back."""
    bars, start = [], t(9, 30)
    for i in range(minutes - 16):
        p = 100 + (0.05 if i % 2 else -0.05)
        bars.append((start + dt.timedelta(minutes=i), p + 0.02, p - 0.02, p, vol))
    sign = 1 if up else -1
    for k in range(15):
        p = 100 * (1 + sign * dip * (k + 1) / 15)
        bars.append((start + dt.timedelta(minutes=minutes - 16 + k), p + 0.02, p - 0.02, p, dip_vol or vol))
    last = bars[-1][3]
    p = last - sign * 0.05 if turn else last + sign * 0.05
    bars.append((start + dt.timedelta(minutes=minutes - 1), p + 0.02, p - 0.02, p, dip_vol or vol))
    return bars


def test_buys_a_calm_stretch_below_vwap_that_turns_up():
    act, d = V.reversion_signal(stretched(), t(11, 0))
    assert act == "BUY" and d["z"] <= -2 and d["dev_pct"] <= -0.4


def test_sells_a_calm_stretch_above_vwap():
    assert V.reversion_signal(stretched(up=True), t(11, 0))[0] == "SELL"


def test_no_fade_on_volume_spike_before_turn_small_move_or_wrong_time():
    act, d = V.reversion_signal(stretched(dip_vol=5000), t(11, 0))
    assert act is None and "looks like a real move" in d["why"]
    act, d = V.reversion_signal(stretched(turn=False), t(11, 0))
    assert act is None and "not turning back" in d["why"]
    act, d = V.reversion_signal(stretched(dip=0.002), t(11, 0))
    assert act is None and "from VWAP" in d["why"]
    assert V.reversion_signal(stretched(), t(9, 50))[0] is None           # before 10:00
    assert V.reversion_signal(stretched(), t(15, 40))[0] is None          # after 15:30
    assert V.reversion_signal(stretched(minutes=20), t(11, 0))[0] is None  # too few bars (but in time window)


def test_extended_hours_bars_are_ignored_for_vwap():
    pre = [(t(8, 0) + dt.timedelta(minutes=i), 90.0, 90.0, 90.0, 50000) for i in range(60)]   # big premarket at 90
    assert V.reversion_signal(pre + stretched(), t(11, 0))[0] == "BUY"


def test_reversion_exit_rules():
    o = t(11, 0)
    assert V.reversion_exit(1, 100, o, 98.9, 100.5, t(11, 5)) == "stop"
    assert V.reversion_exit(1, 100, o, 100.6, 100.5, t(11, 5)) == "vwap target"
    assert V.reversion_exit(-1, 100, o, 99.4, 99.5, t(11, 5)) == "vwap target"
    assert V.reversion_exit(1, 100, o, 100.2, 100.5, t(11, 5)) == ""
    assert V.reversion_exit(1, 100, o, 100.2, 100.5, t(12, 0)) == "time"
    assert V.reversion_exit(1, 100, t(15, 30), 100.2, 100.5, t(15, 55)) == "end of day"


def test_simulate_day_finds_the_trade_and_exits_at_vwap():
    bars = stretched()
    p = bars[-1][3]
    for i in range(1, 30):                                   # drifts back up to VWAP
        p += 0.05
        bars.append((t(11, 0) + dt.timedelta(minutes=i - 1), p + 0.02, p - 0.02, p, 1000))
    trades = V.simulate_day(bars)
    assert len(trades) == 1 and trades[0]["side"] == 1 and trades[0]["reason"] == "vwap target"
    assert trades[0]["ret"] > 0


def test_simulate_day_stop():
    bars = stretched()
    p = bars[-1][3]
    for i in range(1, 30):
        p -= 0.1
        bars.append((t(11, 0) + dt.timedelta(minutes=i - 1), p + 0.02, p - 0.02, p, 1000))
    tr = V.simulate_day(bars)
    assert tr[0]["reason"] == "stop" and abs(tr[0]["ret"] + V.STOP_PCT + 0.0004) < 1e-9


# ---------------------------------------------------------------- pattern trader, --strategy reversion
def rev_trader(clock):
    b = FakeTrader()
    b.args = SimpleNamespace(trade=True, pattern_slots=0, strategy="reversion")
    b.clock = clock
    return b


def test_reversion_mode_enters_and_records(tmp_files, monkeypatch):
    monkeypatch.setattr(P, "load_watchlist", lambda: ["AMD"])
    b = rev_trader(t(11, 0))
    b.barsets["AMD"] = stretched()
    b.cycle()
    assert b.orders == [("AMD", "BUY", 1000, "rth")] and b.state["open"]["AMD"]["source"] == "vwap-reversion"
    d = [json.loads(x) for x in (tmp_files / "pattern_decisions.jsonl").read_text().splitlines()]
    assert d[-1]["kind"] == "vwap-reversion" and d[-1]["pattern"]["z"] <= -2


def test_reversion_mode_skips_stocks_with_recent_news(tmp_files, monkeypatch):
    monkeypatch.setattr(P, "load_watchlist", lambda: ["AMD"])
    (tmp_files / "suggester_ratings.jsonl").write_text(json.dumps(
        {"at": t(10, 30).isoformat(), "ticker": "AMD", "impact": "low", "direction": "none"}) + "\n")
    b = rev_trader(t(11, 0))
    b.barsets["AMD"] = stretched()
    b.cycle()
    assert b.orders == []
    b.clock = t(11, 31)                                     # news now more than an hour old
    b.barsets["AMD"] = [(x[0] + dt.timedelta(minutes=31), *x[1:]) for x in stretched()]
    b.cycle()
    assert b.orders == [("AMD", "BUY", 1000, "rth")]


def test_reversion_mode_exits_at_vwap(tmp_files, monkeypatch):
    monkeypatch.setattr(P, "load_watchlist", lambda: [])
    b = rev_trader(t(11, 10))
    b.state["open"]["AMD"] = {"side": 1, "qty": 100, "entry": 98.8, "opened": t(11, 0).isoformat(),
                              "source": "vwap-reversion"}
    b.broker["AMD"] = (100, 98.8)
    b.barsets["AMD"] = stretched()
    vw = V.session_vwap(b.barsets["AMD"], DAY)
    b.px["AMD"] = 99.0                                       # still below VWAP: hold
    b.cycle()
    assert b.orders == []
    b.px["AMD"] = vw + 0.01
    b.cycle()
    assert b.orders == [("AMD", "SELL", 100, "rth")] and "AMD" not in b.state["open"]


def test_reversion_mode_drops_news_entries_but_keeps_news_exits(tmp_files, monkeypatch):
    from test_news_pair import write_sug
    monkeypatch.setattr(P, "load_watchlist", lambda: [])
    b = rev_trader(t(11, 0))
    write_sug(tmp_files, "ORCL", created=t(10, 59))
    b.cycle()
    d = [json.loads(x) for x in (tmp_files / "pattern_decisions.jsonl").read_text().splitlines()]
    assert b.orders == [] and d[-1]["outcome"] == "dropped" and "reversion" in d[-1]["why"]
    b.state["open"]["NVDA"] = {"side": 1, "qty": 10, "entry": 100.0, "opened": t(11, 0).isoformat(), "source": "news"}
    b.broker["NVDA"] = (10, 100.0)
    write_sug(tmp_files, "NVDA", action="SELL", kind="exit", created=t(11, 0), sid="x2")
    b.cycle()
    assert ("NVDA", "SELL", 10, "rth") in b.orders


def test_reversion_mode_waits_outside_regular_hours(tmp_files, monkeypatch):
    monkeypatch.setattr(P, "load_watchlist", lambda: ["AMD"])
    b = rev_trader(t(11, 0))
    b.sess = "ext"
    b.barsets["AMD"] = stretched()
    b.cycle()
    assert b.orders == []
