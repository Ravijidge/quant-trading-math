"""Offline tests for intraday_momentum_bot.py: a fake IBKR with a fast-forwarding clock.

    python -m pytest strategies/test_intraday_bot.py -q
"""
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import intraday_momentum_bot as M  # noqa: E402

NY = M.NY
DAY = dt.date(2026, 12, 8)  # a Tuesday


class FakeTrade:
    def __init__(self, action, qty, kind):
        self.order = SimpleNamespace(action=action, totalQuantity=qty, orderType=kind)
        self.orderStatus = SimpleNamespace(status="Submitted", avgFillPrice=0.0)

    def isDone(self):
        return self.orderStatus.status in ("Filled", "Cancelled")


class FakeIB:
    def __init__(self, bot):
        self.bot = bot

    def isConnected(self):
        return True

    def sleep(self, s):
        self.bot.clock += dt.timedelta(seconds=s)
        self.bot.settle()

    def cancelOrder(self, order):
        for t in self.bot.trades:
            if t.order is order and not t.isDone():
                t.orderStatus.status = "Cancelled"


class FakeBot(M.Bot):
    def __init__(self, trade, start, path, prev_close=100.0, session=(dt.time(9, 30), dt.time(16, 0)), pos=0, news=False):
        self.args = SimpleNamespace(trade=trade, long_only=False, once=True, news_filter=news, llm="claude")
        self.prev_date = None
        self.acct, self.clock, self.path, self.pc = "DU123", start, path, prev_close
        self.session, self.pos, self.trades = session, pos, []
        self.ib = FakeIB(self)

    def now(self):
        return self.clock

    def connect(self):
        pass

    def realtime(self):
        return getattr(self, "live", (True, ""))

    def session_today(self, day):
        if not self.session:
            return None
        return tuple(dt.datetime.combine(day, t, NY) for t in self.session)

    def prev_close(self, day):
        return self.pc

    def price_at(self, when):
        return self.path(when.time())

    def net_liq(self):
        return 1_000_000.0

    def position(self):
        return self.pos

    def open_orders(self):
        mine = [("QQQ", t.order.orderType, "intraday_momentum", t) for t in self.trades if not t.isDone()]
        return mine + list(getattr(self, "foreign_orders", []))

    def avg_cost(self):
        return getattr(self, "cost", 100.0)

    def other_positions(self):
        return dict(getattr(self, "others", {}))

    def order(self, side, qty, kind="MKT"):
        t = FakeTrade(side, qty, kind)
        self.trades.append(t)
        if kind == "MKT":
            self.fill(t, self.price_at(self.clock))
        return t

    def fill(self, t, px):
        t.orderStatus.status, t.orderStatus.avgFillPrice = "Filled", px
        self.pos += t.order.totalQuantity * (1 if t.order.action == "BUY" else -1)

    def outside_fill(self, action):
        return getattr(self, "outside", (None, 0))

    def settle(self):  # MOC orders fill at the 16:00 close
        hand = getattr(self, "hand_close", None)          # (time, shares the user closes by hand)
        if hand and self.clock.time() >= hand[0]:
            self.pos -= hand[1]
            self.hand_close = None
        if self.clock.time() >= dt.time(16, 0):
            for t in self.trades:
                if t.order.orderType == "MOC" and not t.isDone():
                    self.fill(t, self.path(dt.time(16, 0)))


def at(h, m=0):
    return dt.datetime.combine(DAY, dt.time(h, m), NY)


def rows(tmp_path):
    with open(tmp_path / "log.csv") as f:
        return list(csv.DictReader(f))


@pytest.fixture(autouse=True)
def tmp_log(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "LOG_CSV", tmp_path / "log.csv")
    monkeypatch.setattr(M, "HERE", tmp_path)
    monkeypatch.setattr(M, "NEWS_LOG", tmp_path / "news_log.jsonl")


def up_day(t):      # gaps up by 10:00, drifts up into the close
    return 101.0 if t < dt.time(15, 0) else 102.0 if t < dt.time(16, 0) else 103.0


def down_then_rip(t):  # down morning (short signal), then rallies hard after 15:00
    if t < dt.time(15, 0):
        return 99.0
    return 99.0 + 0.1 * ((t.hour - 15) * 60 + t.minute)  # rallies ~2% in 20 minutes


def test_pure_functions():
    assert M.signal(100, 101) == 1 and M.signal(100, 99) == -1 and M.signal(100, 100) == 0 and M.signal(None, 1) == 0
    lh = "20261208:0930-20261208:1600;20261209:CLOSED;20261210:0930-20261210:1300"
    assert M.regular_session(lh, dt.date(2026, 12, 8))[1].time() == dt.time(16, 0)
    assert M.regular_session(lh, dt.date(2026, 12, 9)) is None
    assert M.regular_session(lh, dt.date(2026, 12, 10))[1].time() == dt.time(13, 0)
    assert M.shares(1_000_000, 500) == 1000


def test_dry_run_long_day(tmp_path):
    b = FakeBot(trade=False, start=at(8), path=up_day)
    b.run_day()
    r = rows(tmp_path)[0]
    assert r["signal"] == "1" and not b.trades and b.pos == 0
    assert float(r["entry"]) == 102.0 and float(r["exit"]) == 103.0 and int(r["qty"]) == 4901


def test_trade_long_exits_on_close(tmp_path):
    b = FakeBot(trade=True, start=at(8), path=up_day)
    b.run_day()
    r = rows(tmp_path)[0]
    kinds = [(t.order.action, t.order.orderType, t.orderStatus.status) for t in b.trades]
    assert kinds == [("BUY", "MKT", "Filled"), ("SELL", "MOC", "Filled")]
    assert b.pos == 0 and float(r["exit"]) == 103.0 and float(r["pnl_usd"]) > 0


def test_short_safety_stop(tmp_path):
    b = FakeBot(trade=True, start=at(8), path=down_then_rip)
    b.run_day()
    r = rows(tmp_path)[0]
    kinds = [(t.order.action, t.order.orderType, t.orderStatus.status) for t in b.trades]
    assert kinds[0] == ("SELL", "MKT", "Filled") and kinds[1] == ("BUY", "MOC", "Cancelled")
    assert kinds[2] == ("BUY", "MKT", "Filled") and b.pos == 0
    assert r["note"] == "safety stop" and float(r["pnl_usd"]) < 0
    assert float(r["pnl_usd"]) >= -1.1 * M.MAX_LOSS * 1_000_000  # stopped near the 1% limit, not at the close


def test_skips_half_day_and_late_start(tmp_path):
    b = FakeBot(trade=True, start=at(8), path=up_day, session=(dt.time(9, 30), dt.time(13, 0)))
    b.run_day()
    late = FakeBot(trade=True, start=at(15, 30), path=up_day)
    late.run_day()
    assert not b.trades and not late.trades and not (tmp_path / "log.csv").exists()


def test_flattens_leftover_position(tmp_path):
    b = FakeBot(trade=True, start=at(8), path=up_day, pos=300)
    b.run_day()
    assert b.trades[0].order.action == "SELL" and b.trades[0].order.totalQuantity == 300
    assert b.pos == 0


# ---------------------------------------------------------------- news filter
import news_filter as N  # noqa: E402

HEADS = [(dt.datetime(2026, 12, 8, 14, 0, tzinfo=dt.timezone.utc), "BRFG", "QQQ", "Fed chair to speak at 3:30 PM ET")]


class FakeClient:
    def __init__(self, answer=None, exc=None):
        self.answer, self.exc, self.calls = answer, exc, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return SimpleNamespace(content=[SimpleNamespace(text=self.answer)])


def test_rate_day_parses_and_fails_safe():
    ok = FakeClient('Sure: {"rating": "Avoid", "confidence": 0.8, "reason": "Fed at 15:30", "key_headlines": ["x"]}')
    v = N.rate_day(HEADS, -1, "key", client=ok)
    assert v["rating"] == "avoid" and v["confidence"] == 0.8 and not v["error"]
    assert "SHORT QQQ" in ok.calls[0]["messages"][0]["content"] and ok.calls[0]["model"] == N.MODEL
    for client, err in [(FakeClient("no json here"), "no JSON"), (FakeClient('{"rating": "panic"}'), "unknown rating"),
                        (FakeClient(exc=TimeoutError("slow")), "TimeoutError")]:
        v = N.rate_day(HEADS, 1, "key", client=client)
        assert v["rating"] == "normal" and err in v["error"]
    assert N.rate_day([], 1, "key", client=ok)["error"] == "no headlines"
    assert N.rate_day(HEADS, 1, None)["error"] == "no ANTHROPIC_API_KEY"


def test_clean_and_key(tmp_path, monkeypatch):
    assert N.clean("{A:800015:L:en:K:-0.97:C:0.97}!Nasdaq slides 3%") == "Nasdaq slides 3%"
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (tmp_path / ".env").write_text('OTHER=1\nANTHROPIC_API_KEY="sk-test"\n')
    assert N.load_api_key(tmp_path) == "sk-test"


@pytest.mark.parametrize("rating,qty_frac,note", [("avoid", 0, "skipped by news filter"), ("cautious", 0.5, ""), ("normal", 1, "")])
def test_news_filter_sizes_trade(tmp_path, monkeypatch, rating, qty_frac, note):
    monkeypatch.setattr(N, "fetch_headlines", lambda ib, start, end: HEADS)
    monkeypatch.setattr(N, "rate_day", lambda heads, d, key, provider="claude": {"rating": rating, "confidence": 0.7, "reason": "r",
                                                               "key_headlines": [], "error": "", "n_headlines": len(heads), "model": "m"})
    b = FakeBot(trade=True, start=at(8), path=up_day, news=True)
    b.run_day()
    r = rows(tmp_path)[0]
    full = int(r["full_qty"])
    assert r["news_rating"] == rating and int(r["qty"]) == math.floor(full * qty_frac) and r["note"] == note
    assert float(r["plain_pnl_usd"]) > 0 and abs(float(r["pnl_usd"]) - qty_frac * float(r["plain_pnl_usd"])) < 1
    assert len(b.trades) == (0 if rating == "avoid" else 2) and b.pos == 0
    assert json.loads((tmp_path / "news_log.jsonl").read_text())["rating"] == rating


try:
    import google.genai  # noqa: F401  (optional: only needed for the Gemini provider)
    HAVE_GENAI = True
except ImportError:
    HAVE_GENAI = False
needs_genai = pytest.mark.skipif(not HAVE_GENAI, reason="optional google-genai not installed (pip install google-genai)")


class FakeGemini:
    """errors: list of exceptions raised by successive calls (None = succeed)."""
    def __init__(self, text=None, exc=None, errors=None):
        self.text, self.calls = text, []
        self.errors = list(errors) if errors is not None else ([exc] * 99 if exc else [])
        self.models = self

    def generate_content(self, **kw):
        self.calls.append(kw)
        e = self.errors.pop(0) if self.errors else None
        if e:
            raise e
        return SimpleNamespace(text=self.text)


@needs_genai
def test_gemini_provider(tmp_path, monkeypatch):
    g = FakeGemini('{"rating": "cautious", "confidence": 0.6, "reason": "Fed speaker", "key_headlines": []}')
    v = N.rate_day(HEADS, 1, "key", client=g, provider="gemini")
    assert v["rating"] == "cautious" and v["model"] == N.GEMINI_MODEL and not v["error"]
    cfg = g.calls[0]["config"]
    assert g.calls[0]["model"] == N.GEMINI_MODEL and cfg.response_mime_type == "application/json" and "risk filter" in cfg.system_instruction
    assert N.rate_day(HEADS, 1, "key", client=FakeGemini(exc=RuntimeError("429 quota")), provider="gemini",
                      sleep=lambda s: None)["rating"] == "normal"
    assert N.rate_day(HEADS, 1, None, provider="gemini")["error"] == "no GEMINI_API_KEY / GOOGLE_API_KEY"
    for n in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(n, raising=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=g-test\n")
    assert N.load_api_key(tmp_path, "gemini") == "g-test" and N.load_api_key(tmp_path, "claude") is None


GOOD = '{"rating": "avoid", "confidence": 0.9, "reason": "Fed", "key_headlines": []}'
BUSY = RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")


@needs_genai
def test_gemini_retries_then_succeeds():
    waits = []
    g = FakeGemini(GOOD, errors=[BUSY, BUSY, None])
    v = N.rate_day(HEADS, 1, "key", client=g, provider="gemini", sleep=waits.append)
    assert v["rating"] == "avoid" and v["model"] == N.GEMINI_MODEL and waits == [5, 20] and len(g.calls) == 3


@needs_genai
def test_gemini_falls_back_to_lighter_model():
    g = FakeGemini(GOOD, errors=[BUSY, BUSY, BUSY, None])
    v = N.rate_day(HEADS, 1, "key", client=g, provider="gemini", sleep=lambda s: None)
    assert v["rating"] == "avoid" and v["model"] == N.GEMINI_FALLBACK and "attempt 3" in v["retries"]
    assert [c["model"] for c in g.calls] == [N.GEMINI_MODEL] * 3 + [N.GEMINI_FALLBACK]


@needs_genai
def test_gemini_all_busy_or_billing_fails_safe():
    g = FakeGemini(GOOD, exc=BUSY)
    v = N.rate_day(HEADS, 1, "key", client=g, provider="gemini", sleep=lambda s: None)
    assert v["rating"] == "normal" and "503" in v["error"] and len(g.calls) == 6
    bill = FakeGemini(GOOD, exc=RuntimeError("402 RESOURCE_EXHAUSTED prepayment credits are depleted"))
    v = N.rate_day(HEADS, 1, "key", client=bill, provider="gemini", sleep=lambda s: 1 / 0)
    assert v["rating"] == "normal" and "402" in v["error"] and len(bill.calls) == 1   # no pointless retries


def openai_reply(text):
    return {"choices": [{"message": {"content": text}}]}


@pytest.mark.parametrize("prov,url", [("groq", "api.groq.com"), ("openrouter", "openrouter.ai"),
                                      ("huggingface", "router.huggingface.co"), ("ollama", "localhost:11434")])
def test_openai_compatible_providers(monkeypatch, prov, url):
    calls = []
    def fake_post(u, headers, payload, timeout=60):
        calls.append((u, headers, payload))
        assert payload["response_format"] == {"type": "json_object"}
        return openai_reply("<think>maybe {not json}</think>" + GOOD)
    monkeypatch.setattr(N, "_http_post", fake_post)
    monkeypatch.delenv("NEWS_LLM_MODEL", raising=False)
    v = N.rate_day(HEADS, -1, None if prov == "ollama" else "key", provider=prov, sleep=lambda s: None)
    assert v["rating"] == "avoid" and not v["error"] and v["model"] == N.OPENAI_COMPAT[prov][1]
    u, h, p = calls[0]
    assert url in u and u.endswith("/chat/completions") and p["messages"][0]["role"] == "system"
    assert "SHORT QQQ" in p["messages"][1]["content"]


def test_openai_compatible_retry_key_and_model_override(monkeypatch):
    seq = [RuntimeError("429 rate limited"), openai_reply(GOOD)]
    def fake_post(u, headers, payload, timeout=60):
        x = seq.pop(0)
        if isinstance(x, Exception):
            raise x
        assert payload["model"] == "my-model"
        return x
    monkeypatch.setattr(N, "_http_post", fake_post)
    monkeypatch.setenv("NEWS_LLM_MODEL", "my-model")
    waits = []
    v = N.rate_day(HEADS, 1, "key", provider="groq", sleep=waits.append)
    assert v["rating"] == "avoid" and waits == [5] and v["model"] == "my-model"
    monkeypatch.delenv("NEWS_LLM_MODEL")
    assert N.rate_day(HEADS, 1, None, provider="groq")["error"] == "no GROQ_API_KEY"
    monkeypatch.setattr(N, "_http_post", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("401 invalid key")))
    assert N.rate_day(HEADS, 1, "bad", provider="openrouter", sleep=lambda s: 1 / 0)["rating"] == "normal"


def test_huggingface_key_names(tmp_path, monkeypatch):
    for n in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "hf_x")
    assert N.load_api_key(tmp_path, "huggingface") == "hf_x"
    assert N.rate_day(HEADS, 1, None, provider="huggingface")["error"] == "no HF_TOKEN / HUGGINGFACE_HUB_TOKEN"


def test_parse_tolerates_plain_words_and_reports_raw_text():
    assert N.parse_verdict("Rating: Cautious -- Fed speaker at 3:30")["rating"] == "cautious"
    assert N.parse_verdict("```json\n" + GOOD + "\n```")["rating"] == "avoid"
    for bad in ("I think it is normal, but maybe avoid", "", "{broken json"):
        with pytest.raises(ValueError, match="no JSON in answer"):
            N.parse_verdict(bad)


def test_openrouter_retries_unreadable_answer_and_logs_model(monkeypatch):
    replies = [{"choices": [{"message": {"content": "Sure! Here's my analysis of the headlines..."}}], "model": "some/free-a"},
               {"choices": [{"message": {"content": GOOD}}], "model": "other/free-b"}]
    monkeypatch.setattr(N, "_http_post", lambda *a, **k: replies.pop(0))
    monkeypatch.delenv("NEWS_LLM_MODEL", raising=False)
    v = N.rate_day(HEADS, 1, "key", provider="openrouter", sleep=lambda s: None)
    assert v["rating"] == "avoid" and v["model"] == "other/free-b" and "attempt 1: ValueError" in v["retries"]


def test_openrouter_never_readable_fails_safe_with_snippet(monkeypatch):
    monkeypatch.setattr(N, "_http_post", lambda *a, **k: {"choices": [{"message": {"content": "blah blah"}}], "model": "x/free"})
    v = N.rate_day(HEADS, 1, "key", provider="openrouter", sleep=lambda s: None)
    assert v["rating"] == "normal" and "blah blah" in v["error"] and "x/free" in v["error"]


def test_load_dotenv_sets_model_but_system_wins(tmp_path, monkeypatch):
    monkeypatch.delenv("NEWS_LLM_MODEL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-system")
    (tmp_path / ".env").write_text('\ufeff# comment\nOPENROUTER_API_KEY=from-file\nNEWS_LLM_MODEL="nvidia/x:free"\n\nBROKEN LINE\n',
                                    encoding="utf-8")
    loaded = N.load_dotenv(tmp_path)
    import os
    assert loaded == ["NEWS_LLM_MODEL"] and os.environ["NEWS_LLM_MODEL"] == "nvidia/x:free"
    assert os.environ["OPENROUTER_API_KEY"] == "from-system"
    calls = []
    monkeypatch.setattr(N, "_http_post", lambda u, h, p, timeout=60: calls.append(p) or {"choices": [{"message": {"content": GOOD}}]})
    N.rate_day(HEADS, 1, "k", provider="openrouter")
    assert calls[0]["model"] == "nvidia/x:free"


# ---------------------------------------------------------------- startup checks
def pending(action, qty, kind="MOC"):
    t = FakeTrade(action, qty, kind)
    return t


def test_restart_mid_trade_resumes_and_keeps_close_order(tmp_path, caplog):
    b = FakeBot(trade=True, start=at(15, 20), path=up_day, pos=4900)
    b.cost = 102.0
    b.trades.append(pending("SELL", 4900))                        # the 16:00 close order placed before the restart
    b.startup_check()
    assert "resuming today's trade" in caplog.text
    b.run_day()
    r = rows(tmp_path)[0]
    assert [(t.order.orderType, t.orderStatus.status) for t in b.trades] == [("MOC", "Filled")]   # no extra sell
    assert b.pos == 0 and r["note"] == "resumed after restart" and float(r["exit"]) == 103.0
    assert abs(float(r["pnl_usd"]) - (103 / 102 - 1) * 4900 * 102) < 0.5


def test_restart_mid_trade_safety_stop_still_works(tmp_path):
    b = FakeBot(trade=True, start=at(15, 5), path=down_then_rip, pos=-5050)    # short, market rips after 15:00
    b.cost = 99.0
    b.trades.append(pending("BUY", 5050))
    b.startup_check(); b.run_day()
    kinds = [(t.order.orderType, t.orderStatus.status) for t in b.trades]
    assert kinds == [("MOC", "Cancelled"), ("MKT", "Filled")] and b.pos == 0
    assert "safety stop" in rows(tmp_path)[0]["note"]


def test_pending_close_order_without_position_is_cancelled(caplog):
    b = FakeBot(trade=True, start=at(8), path=up_day)
    stale = pending("SELL", 100)
    b.trades.append(stale)
    b.startup_check()
    assert stale.orderStatus.status == "Cancelled" and "would open a new one" in caplog.text


def test_startup_cancels_own_stale_orders_logs_others(caplog):
    b = FakeBot(trade=True, start=at(8), path=up_day)
    stale_entry = pending("BUY", 100, "MKT")
    b.trades.append(stale_entry)
    other = FakeTrade("BUY", 10, "LMT")
    b.foreign_orders = [("NVDA", "LMT", "news_trader", other)]
    b.others = {"NVDA": 1000, "SPY": -5}
    b.startup_check()
    assert stale_entry.orderStatus.status == "Cancelled" and other.orderStatus.status == "Submitted"
    assert "NOT managed by this bot" in caplog.text and "NVDA +1000" in caplog.text and "SPY -5" in caplog.text


def test_leftover_without_close_order_is_sold_in_regular_hours():
    b = FakeBot(trade=True, start=at(8), path=up_day, pos=-250)
    b.startup_check(); b.run_day()
    assert b.trades[0].order.action == "BUY" and b.trades[0].order.totalQuantity == 250 and b.trades[0].order.orderType == "MKT"


def test_no_entry_without_real_time_prices(tmp_path, caplog):
    b = FakeBot(trade=True, start=at(8), path=up_day)
    b.live = (False, "IBKR sends delayed prices (warning 10167)")
    with caplog.at_level("WARNING"):
        b.run_day()
    r = rows(tmp_path)[0]
    assert b.trades == [] and b.pos == 0 and "no real-time prices" in r["note"]
    assert "NOT entering BUY" in caplog.text


def test_qqq_closed_by_hand_cancels_the_close_order_and_stays_flat(tmp_path):
    b = FakeBot(trade=True, start=at(8), path=up_day)
    b.hand_close, b.outside = (dt.time(15, 20), 4901), (102.5, 4901)     # user sells everything at 15:20
    b.run_day()
    r = rows(tmp_path)[0]
    kinds = [(t.order.action, t.order.orderType, t.orderStatus.status) for t in b.trades]
    assert kinds == [("BUY", "MKT", "Filled"), ("SELL", "MOC", "Cancelled")]    # no reverse position at 16:00
    assert b.pos == 0 and float(r["exit"]) == 102.5 and "closed outside the bot" in r["note"]
    assert abs(float(r["pnl_usd"]) - 0.5 * 4901) < 1                      # bought @102, sold by hand @102.50


def test_qqq_partly_closed_by_hand_resizes_the_close_order(tmp_path):
    b = FakeBot(trade=True, start=at(8), path=up_day)
    b.hand_close, b.outside = (dt.time(15, 20), 1000), (102.5, 1000)
    b.run_day()
    r = rows(tmp_path)[0]
    mocs = [(t.order.totalQuantity, t.orderStatus.status) for t in b.trades if t.order.orderType == "MOC"]
    assert mocs == [(4901, "Cancelled"), (3901, "Filled")] and b.pos == 0
    assert int(r["qty"]) == 3901 and "1000 closed outside the bot @ 102.50" in r["note"]


def test_user_qqq_trade_after_hand_close_is_left_alone(tmp_path):
    b = FakeBot(trade=True, start=at(8), path=up_day)
    b.hand_close, b.outside = (dt.time(15, 20), 4901 + 100), (102.5, 4901)  # sold everything and went 100 short
    b.run_day()
    assert b.pos == -100 and [t.order.orderType for t in b.trades] == ["MKT", "MOC"]
