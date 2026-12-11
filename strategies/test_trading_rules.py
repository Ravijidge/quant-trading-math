"""Tests for trading_rules.py (market hours, exits, watchlist) -- shared by the suggester and the pattern trader."""
import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import trading_rules as R  # noqa: E402

T0 = dt.datetime(2026, 12, 8, 10, 0, tzinfo=R.NY)   # Tuesday 10:00 ET


def test_in_segments():
    hours = "20261208:0400-20261208:2000;20261208:2100-20261209:0400;20261209:CLOSED"
    assert R.in_segments(hours, T0) and not R.in_segments(hours, T0.replace(hour=20, minute=30))
    assert R.in_segments(hours, T0.replace(hour=23)) and not R.in_segments(hours, T0 + dt.timedelta(days=1))
    assert not R.in_segments("", T0) and not R.in_segments("garbage-text", T0)


def test_exit_reasons():
    pos = {"side": 1, "entry": 100.0, "opened": T0.isoformat()}
    assert R.exit_reason(pos, 97.9, T0) == "stop" and R.exit_reason(pos, 104.1, T0) == "target"
    assert R.exit_reason({**pos, "side": -1}, 102.1, T0) == "stop"
    assert R.exit_reason({**pos, "side": -1}, 95.9, T0) == "target"
    assert R.exit_reason(pos, 100.5, T0 + dt.timedelta(minutes=121)) == "time"
    late = {**pos, "opened": T0.replace(hour=19, minute=40).isoformat()}
    assert R.exit_reason(late, 100.5, T0.replace(hour=19, minute=55)) == "session break"
    assert R.exit_reason(late, 100.5, T0.replace(hour=19, minute=45)) is None
    assert R.exit_reason(pos, 100.5, T0.replace(hour=11)) is None
    friday = T0.replace(day=11, hour=19, minute=51)
    assert R.exit_reason({**pos, "opened": friday.isoformat()}, 100.5, friday) == "session break"


def test_watchlist_file(tmp_path):
    wl = R.load_watchlist()                                    # the real strategies/watchlist.txt
    assert len(wl) == 21 and {"CRWD", "PANW", "AMD", "TSM", "NVDA"} <= set(wl) and "QQQ" not in wl
    f = tmp_path / "w.txt"
    f.write_text("﻿# comment\ncrwd  # CrowdStrike\n\nnvda, qqq\nNVDA\n", encoding="utf-8")
    assert R.load_watchlist(f) == ("CRWD", "NVDA")
    assert R.load_watchlist(tmp_path / "missing.txt") == R.DEFAULT_WATCHLIST
    f.write_text("# only comments\n")
    assert R.load_watchlist(f) == R.DEFAULT_WATCHLIST


class _Event:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, h):
        self.handlers.append(h)
        return self

    def __isub__(self, h):
        self.handlers.remove(h)
        return self


class _QuoteIB:
    def __init__(self, price=100.0, kind=1, warn=None):
        self.errorEvent, self.price, self.kind, self.warn = _Event(), price, kind, warn

    def reqTickers(self, c):
        if self.warn:
            for h in list(self.errorEvent.handlers):
                h(1, self.warn, "Requested market data is not subscribed", c)
        return [SimpleNamespace(marketPrice=lambda: self.price, close=99.0, marketDataType=self.kind)]


def test_live_quote_spots_delayed_and_frozen_prices():
    c = SimpleNamespace(conId=5)
    assert R.live_quote(_QuoteIB(), c) == (100.0, True, "")
    px, ok, why = R.live_quote(_QuoteIB(warn=10167), c)
    assert px == 100.0 and not ok and "10167" in why
    assert R.live_quote(_QuoteIB(kind=3), c)[1:] == (False, "delayed prices")
    assert R.live_quote(_QuoteIB(kind=2), c)[1] is False
    assert R.live_quote(_QuoteIB(price=float("nan")), c)[0] == 99.0     # falls back to the close
    ib = _QuoteIB(warn=10167)
    R.live_quote(ib, c)
    assert ib.errorEvent.handlers == []                                  # listener removed afterwards
