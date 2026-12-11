"""Bot 1 of 2 -- news suggester. Reads news every minute and writes trade SUGGESTIONS. It never places orders.

Every CHECK_MINUTES minutes (default 5; set in start_suggester.bat), whenever the US market is open
(23 hours a day, holidays respected):
  1. collects headlines published in the last FRESH_MIN minutes that it has never seen, from
     - every stock in watchlist.txt
     - every stock you currently hold in the account (so held positions are always watched)
     - top market news: IBKR BroadTape streams for the free providers (if your account gets them) and the
       headlines attached to MARKET_FEEDS (broad-market and sector ETFs)
  2. sends them in ONE batched LLM call, together with your current holdings. For each headline the LLM names
     the US stock it is mainly about (any stock, not only the watchlist) and rates direction, impact, confidence
  3. the RULES (not the LLM) turn ratings into suggestions, appended to suggestions.jsonl:
     - BUY / SELL (new position): impact "high", confidence >= MIN_CONF, direction up / down
     - EXIT (close what you hold): you hold the stock and the news goes against you with impact >= medium and
       confidence >= EXIT_CONF
     Each suggestion expires after EXPIRY_MIN minutes. pattern_trader.py decides whether to act on it.
  4. for BUY / SELL suggestions, a SECOND short AI call sees the price data (price when the headline came out,
     price now, the move since, VWAP, 30-minute range) and sets the ENTRY LIMIT -- the furthest price still worth
     entering at -- or says the move is already priced in. Code rejects limits more than MAX_LIMIT_DIST beyond
     the current price or on the wrong side of it. No price data -> no suggestion. EXIT suggestions get no limit.

    python strategies/news_suggester.py --llm openrouter
Stop with Ctrl+C. Suggestions and every rating: strategies/records/. Memory: strategies/state/. Log: strategies/logs/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
import sys
import time
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent))
import news_filter  # noqa: E402
import paths  # noqa: E402
from trading_rules import in_segments, load_watchlist  # noqa: E402

NY = ZoneInfo("America/New_York")
HERE = Path(__file__).parent
SUGGESTIONS = paths.record("suggestions.jsonl")          # source of truth, read by pattern_trader.py
STATE = paths.state("suggester_state.json")
RATINGS = paths.record("suggester_ratings.jsonl")

CHECK_MINUTES = 5            # default; set it in start_suggester.bat (CHECK_MINUTES=...) or with --check-minutes
FRESH_MIN = 10               # a headline counts as "new" for this long; raised to 2x the interval if that is longer
EXPIRY_MIN = 30
MIN_CONF = 0.7
EXIT_CONF = 0.6
MAX_LLM_CALLS_PER_DAY = 40      # both kinds of AI call count
MAX_LIMIT_DIST = 0.05           # an AI entry limit more than 5% beyond the current price is rejected as unreasonable
REQUEST_GAP_SEC = 0.3
NEWS_TIMEOUT_SEC = 10        # IBKR normally answers in well under a second
MAX_TIMEOUTS = 2             # this many timeouts in one minute = IBKR's data service is down: skip the rest
MARKET_FEEDS = ("SPY", "DIA", "IWM", "SMH", "SOXX", "CIBR")   # their headlines carry market and sector news
NOT_TRADABLE = set(MARKET_FEEDS) | {"QQQ"}                      # ETFs are context, not suggestions; QQQ is the QQQ bot's
BROADTAPE = ("BRFG", "BRFUPDN", "DJNL")
TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")

log = logging.getLogger("suggester")

SYSTEM = """You read brand-new market headlines and judge their likely effect on ONE US-listed stock over the next
1-2 hours. Headlines may come from company feeds, from broad-market feeds, or be about stocks the trader holds.
For EACH headline return:
- ticker: the US stock symbol the headline is MAINLY about (e.g. "NVDA"), or null if it is about the economy,
  the whole market, an index/ETF, a private company, or several companies equally
- direction: "up", "down" or "none" for that stock
- impact: "low" (routine: price-target tweaks, reiterations, minor products, commentary), "medium", or "high"
  (earnings or guidance surprise, major deal/M&A, regulatory action, CEO change, major-firm rating change with a
  big target move, large unexpected event). "high" should be rare.
- confidence: 0.0-1.0 that your direction is right
- reason: a few words
Answer with JSON only: {"items": [{"id": <number>, "ticker": "XYZ"|null, "direction": "up|down|none",
"impact": "low|medium|high", "confidence": 0.0-1.0, "reason": "<short>"}]}"""


LIMIT_SYSTEM = """You set the entry price limit for a news trade that a separate rule has already proposed.
You get the headline, the proposed action (BUY = go long, SELL = go short) and the stock's recent prices.
Decide the furthest price at which entering is STILL worth it, given how much the news has already moved the stock:
- for BUY: the highest price you would still pay (at or above the current price, unless it already ran too far)
- for SELL: the lowest price you would still short at (at or below the current price)
If the move already looks fully priced in, set still_worth_it to false.
Answer with JSON only: {"still_worth_it": true|false, "entry_limit": <price number>, "reason": "<short>"}"""


# ---------------------------------------------------------------- pure logic (unit-tested)
def parse_items(text: str) -> list[dict]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in answer: {text.strip()[:150]!r}")
    items = json.loads(m.group(0)).get("items")
    if not isinstance(items, list):
        raise ValueError("JSON has no 'items' list")
    return items


def clean_ticker(t) -> str | None:
    if not isinstance(t, str):
        return None
    t = t.strip().upper().lstrip("$")
    return t if TICKER_RE.match(t) and t not in NOT_TRADABLE else None


def parse_limit(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in answer: {text.strip()[:150]!r}")
    v = json.loads(m.group(0))
    worth = v.get("still_worth_it")
    if not isinstance(worth, bool):
        raise ValueError("still_worth_it missing")
    try:
        limit = float(v.get("entry_limit"))
    except (TypeError, ValueError):
        limit = None
    if worth and not limit:
        raise ValueError("entry_limit missing")
    return {"still_worth_it": worth, "entry_limit": limit, "reason": str(v.get("reason", ""))[:200]}


def check_limit(action: str, limit: float, now_price: float) -> str | None:
    """Code's sanity check on the AI's limit. Returns a problem description, or None if it's acceptable."""
    if not limit or limit <= 0:
        return "no limit"
    if action == "BUY" and not (now_price * (1 - 0.005) <= limit <= now_price * (1 + MAX_LIMIT_DIST)):
        return f"BUY limit {limit} not within -0.5%..+{MAX_LIMIT_DIST:.0%} of price {now_price}"
    if action == "SELL" and not (now_price * (1 - MAX_LIMIT_DIST) <= limit <= now_price * (1 + 0.005)):
        return f"SELL limit {limit} not within -{MAX_LIMIT_DIST:.0%}..+0.5% of price {now_price}"
    return None


def price_context(bars, published: dt.datetime) -> dict | None:
    """bars: [(time, high, low, close, volume)] 1-minute, oldest first, timezone-aware."""
    if not bars:
        return None
    before = [b for b in bars if b[0] <= published]
    at_news = before[-1][3] if before else bars[0][3]
    now = bars[-1][3]
    last30 = bars[-30:]
    vol = sum(b[4] for b in bars)
    vwap = sum((b[1] + b[2] + b[3]) / 3 * b[4] for b in bars) / vol if vol else None
    return {"price_now": round(now, 4), "price_at_news": round(at_news, 4),
            "move_since_news_pct": round(100 * (now / at_news - 1), 3) if at_news else None,
            "vwap_2h": round(vwap, 4) if vwap else None,
            "high_30m": round(max(b[1] for b in last30), 4), "low_30m": round(min(b[2] for b in last30), 4)}


def make_suggestion(item: dict, holdings: dict, now: dt.datetime) -> dict | None:
    """The rule. holdings: {ticker: signed qty}. Returns a suggestion dict or None."""
    ticker = clean_ticker(item.get("ticker"))
    if not ticker:
        return None
    direction = str(item.get("direction", "")).lower()
    impact = str(item.get("impact", "")).lower()
    try:
        conf = float(item.get("confidence", 0) or 0)
    except (TypeError, ValueError):
        return None
    held = holdings.get(ticker, 0)
    against = (held > 0 and direction == "down") or (held < 0 and direction == "up")
    if held and against and impact in ("medium", "high") and conf >= EXIT_CONF:
        action, kind = ("SELL" if held > 0 else "BUY"), "exit"
    elif not held and impact == "high" and conf >= MIN_CONF and direction in ("up", "down"):
        action, kind = ("BUY" if direction == "up" else "SELL"), "entry"
    else:
        return None
    return {"id": uuid.uuid4().hex[:12], "created": now.isoformat(timespec="seconds"),
            "expires": (now + dt.timedelta(minutes=EXPIRY_MIN)).isoformat(timespec="seconds"),
            "ticker": ticker, "action": action, "kind": kind, "impact": impact, "confidence": conf,
            "reason": str(item.get("reason", ""))[:200]}


# ---------------------------------------------------------------- the bot
class Suggester:
    def __init__(self, args):
        self.args, self.ib, self.acct, self.contracts = args, None, None, {}
        self.api_key, self.codes, self.broadtape_on = None, "", False
        self.timeouts, self.warned_down = 0, False
        self.every = max(1, int(getattr(args, "check_minutes", CHECK_MINUTES) or CHECK_MINUTES))
        self.fresh_min = max(FRESH_MIN, 2 * self.every)
        self.state = {"seen": {}, "day": "", "llm_calls": 0}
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
        from ib_async import IB, Contract
        if self.ib is None:
            self.ib = IB()
        if self.ib.isConnected():
            return
        self.ib.connect(self.args.host, self.args.port, clientId=self.args.client_id, timeout=20, readonly=True)
        accts = self.ib.managedAccounts()
        if not accts or not all(a.startswith("DU") for a in accts):
            self.ib.disconnect()
            sys.exit(f"REFUSING: connected accounts {accts} are not all paper (DU...).")
        self.acct = accts[0]
        providers = [p.code for p in self.ib.reqNewsProviders()]
        self.codes = "+".join(c for c in news_filter.FREE_PROVIDERS if c in providers) or "+".join(providers)
        self.contract("SPY")
        # BroadTape: market-wide headlines about any stock, if the account has these streams
        for code in BROADTAPE:
            if code not in providers:
                continue
            c = Contract(secType="NEWS", exchange=code, symbol=f"{code}:{code}_ALL")
            try:
                q = self.ib.qualifyContracts(c)
                if q and q[0] is not None and c.conId:
                    self.ib.reqMktData(c, "mdoff,292", False, False)
                else:   # no contract id from IBKR: subscribe at the raw API level instead
                    self.ib.client.reqMktData(self.ib.client.getReqId(), c, "mdoff,292", False, False, [])
                self.broadtape_on = True
            except Exception as e:
                log.info("BroadTape %s not available: %s", code, str(e)[:150])
        log.info("connected to %s (suggestions only, no orders), llm=%s, news: %s, BroadTape requested: %s",
                 self.acct, self.args.llm, self.codes or "NONE", self.broadtape_on)

    def contract(self, sym):
        from ib_async import Stock
        if sym not in self.contracts:
            c = Stock(sym, "SMART", "USD")
            self.contracts[sym] = c if (self.ib.qualifyContracts(c) and c.conId) else None
        return self.contracts[sym]

    def session_open(self):
        cd = self.ib.reqContractDetails(self.contract("SPY"))[0]
        return in_segments(cd.tradingHours, self.now())

    def holdings(self):
        """{ticker: signed qty} of stock positions in the account."""
        out = {}
        for p in self.ib.positions(self.acct):
            if p.contract.secType == "STK" and p.position:
                out[p.contract.symbol] = out.get(p.contract.symbol, 0) + int(p.position)
        return out

    def ticker_news(self, symbols, since, tag):
        out = []
        for sym in symbols:
            if self.timeouts >= MAX_TIMEOUTS:
                break                                   # IBKR's data service isn't answering: try again next minute
            c = self.contract(sym)
            if c is None:
                continue
            try:
                news = self.ib.reqHistoricalNews(c.conId, self.codes, since, self.now(), 10, timeout=NEWS_TIMEOUT_SEC)
            except Exception as e:
                log.error("news request for %s failed: %s", sym, str(e)[:120])
                news = []
            if news is None:                            # timed out
                self.timeouts += 1
                if self.timeouts >= MAX_TIMEOUTS and not self.warned_down:
                    log.warning("IBKR is not answering news requests (its historical data service may be down); "
                                "skipping this minute and retrying every minute -- restarting IB Gateway usually fixes it")
                    self.warned_down = True
                news = []
            self.ib.sleep(REQUEST_GAP_SEC)
            for n in news:
                t = n.time if n.time.tzinfo else n.time.replace(tzinfo=dt.timezone.utc)
                out.append({"key": f"{n.providerCode}:{n.articleId}", "time": t, "source": f"{tag} {sym}",
                            "text": news_filter.clean(n.headline)})
        return out

    def broadtape_news(self):
        out = []
        for n in list(self.ib.newsTicks()):
            t = dt.datetime.fromtimestamp(n.timeStamp / (1000 if n.timeStamp > 1e11 else 1), dt.timezone.utc)
            out.append({"key": f"{n.providerCode}:{n.articleId}", "time": t, "source": f"top news {n.providerCode}",
                        "text": news_filter.clean(n.headline)})
        self.ib.newsTicks().clear()
        return out

    def bars(self, sym):
        """Last 2 hours of 1-minute bars incl. extended hours: [(time, high, low, close, volume)]."""
        c = self.contract(sym)
        if c is None:
            return []
        data = self.ib.reqHistoricalData(c, "", "7200 S", "1 min", "TRADES", useRTH=False, formatDate=2, timeout=15) or []
        return [(b.date, float(b.high), float(b.low), float(b.close), float(b.volume)) for b in data]

    def ticker_exists(self, sym):
        return self.contract(sym) is not None

    # -- one cycle
    def collect(self, holdings):
        now = self.now()
        self.timeouts = 0
        since = now - dt.timedelta(minutes=self.fresh_min)
        watch = [s for s in load_watchlist() if s not in holdings]
        held = [s for s in holdings if s != "QQQ"]
        heads = (self.ticker_news(held, since, "held") + self.ticker_news(watch, since, "watchlist")
                 + self.ticker_news(MARKET_FEEDS, since, "market feed") + self.broadtape_news())
        if self.timeouts < MAX_TIMEOUTS and self.warned_down:
            log.info("IBKR news requests are answering again")
            self.warned_down = False
        fresh, texts = [], set()
        for h in heads:
            if h["key"] in self.state["seen"]:
                continue
            self.state["seen"][h["key"]] = now.isoformat()
            norm = re.sub(r"\W+", " ", h["text"].lower()).strip()
            if not norm or norm in texts or now - h["time"] > dt.timedelta(minutes=self.fresh_min):
                continue
            texts.add(norm)
            fresh.append(h)
        return fresh

    def cycle(self):
        today = self.now().date().isoformat()
        if self.state["day"] != today:
            cutoff = (self.now() - dt.timedelta(days=2)).isoformat()
            self.state.update(day=today, llm_calls=0,
                              seen={k: v for k, v in self.state["seen"].items() if v >= cutoff})
        if not self.session_open():
            return "closed"
        holdings = self.holdings()
        fresh = self.collect(holdings)
        made = []
        if fresh and self.state["llm_calls"] >= MAX_LLM_CALLS_PER_DAY:
            log.warning("%d new headline(s) skipped: daily LLM limit (%d) reached", len(fresh), MAX_LLM_CALLS_PER_DAY)
        elif fresh:
            made = self.rate(fresh, holdings)
        self.save()
        return made

    def rate(self, fresh, holdings):
        now = self.now()
        self.state["llm_calls"] += 1
        held = ", ".join(f"{s} {'LONG' if q > 0 else 'SHORT'} {abs(q)}" for s, q in sorted(holdings.items())) or "nothing"
        lines = "\n".join(f"{i}. [{h['source']}] {h['text']}" for i, h in enumerate(fresh))
        user = f"The trader currently holds: {held}.\n\nNew headlines (last {self.fresh_min} minutes):\n{lines}"
        try:
            items, model, _ = news_filter.ask_llm(SYSTEM, user, parse_items, self.args.llm, self.api_key,
                                                  sleep=self.sleep, max_tokens=4000)
        except Exception as e:
            log.error("LLM failed on %d headline(s), no suggestions: %s", len(fresh), str(e)[:200])
            return []
        by_id = {}
        for it in items:
            try:
                by_id[int(it.get("id"))] = it
            except (TypeError, ValueError):
                continue
        made = []
        for i, h in enumerate(fresh):
            it = by_id.get(i, {})
            sug = make_suggestion(it, holdings, now)
            if sug and not self.ticker_exists(sug["ticker"]):
                log.info("ignored unknown ticker %s from: %s", sug["ticker"], h["text"][:80])
                sug = None
            if sug and sug["kind"] == "entry":
                sug = self.add_entry_limit(sug, h)
            with RATINGS.open("a", encoding="utf-8") as f:
                f.write(paths.to_json({"at": now.isoformat(timespec="seconds"), "source": h["source"], "headline": h["text"],
                                    "published": h["time"].isoformat(), "model": model,
                                    **{k: it.get(k) for k in ("ticker", "direction", "impact", "confidence", "reason")},
                                    "suggestion": sug and f"{sug['action']} {sug['ticker']} ({sug['kind']})"}) + "\n")
            if sug:
                sug.update(headline=h["text"], source=h["source"], model=model)
                with SUGGESTIONS.open("a", encoding="utf-8") as f:
                    f.write(paths.to_json(sug) + "\n")
                made.append(sug)
                log.info("SUGGEST %s %s (%s, %s, conf %.2f)%s until %s | %s", sug["action"], sug["ticker"], sug["kind"],
                         sug["impact"], sug["confidence"],
                         f" limit {sug['entry_limit']} (now {sug['price_now']})" if "entry_limit" in sug else "",
                         sug["expires"][11:16], h["text"][:90])
            else:
                log.info("news [%s] %s -> %s %s/%s, no suggestion", h["source"], h["text"][:80], it.get("ticker"),
                         it.get("direction"), it.get("impact"))
        return made

    def add_entry_limit(self, sug, h):
        """Second AI call: the entry price limit. Returns the suggestion with the limit, or None to drop it."""
        ctx = price_context(self.bars(sug["ticker"]), h["time"])
        if not ctx:
            log.info("no suggestion for %s: no price data to set an entry limit", sug["ticker"])
            return None
        if self.state["llm_calls"] >= MAX_LLM_CALLS_PER_DAY:
            log.warning("no suggestion for %s: daily AI limit reached before setting the entry limit", sug["ticker"])
            return None
        self.state["llm_calls"] += 1
        user = (f"Proposed: {sug['action']} {sug['ticker']} ({'long' if sug['action'] == 'BUY' else 'short'}).\n"
                f"Headline (published {h['time'].astimezone(NY):%H:%M} New York time): {h['text']}\n"
                f"First rating: impact {sug['impact']}, confidence {sug['confidence']}, reason: {sug['reason']}\n"
                f"Prices (USD): {json.dumps(ctx)}")
        try:
            lim, _, _ = news_filter.ask_llm(LIMIT_SYSTEM, user, parse_limit, self.args.llm, self.api_key,
                                            sleep=self.sleep, max_tokens=1500)
        except Exception as e:
            log.error("no suggestion for %s: AI entry-limit call failed: %s", sug["ticker"], str(e)[:150])
            return None
        if not lim["still_worth_it"]:
            log.info("no suggestion for %s: AI says already priced in (%s, moved %s%% since the news)",
                     sug["ticker"], lim["reason"], ctx["move_since_news_pct"])
            return None
        problem = check_limit(sug["action"], lim["entry_limit"], ctx["price_now"])
        if problem:
            log.warning("no suggestion for %s: AI entry limit rejected (%s)", sug["ticker"], problem)
            return None
        sug.update(entry_limit=round(lim["entry_limit"], 2), limit_reason=lim["reason"], **ctx)
        return sug

    def save(self):
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(paths.to_json(self.state, indent=1))
        tmp.replace(STATE)

    def run(self):
        self.api_key = news_filter.load_api_key(HERE.parent, self.args.llm)
        if not self.api_key and news_filter.KEY_NAMES[self.args.llm]:
            sys.exit(f"No API key for {self.args.llm}: set {' or '.join(news_filter.KEY_NAMES[self.args.llm])}")
        first = True
        while True:
            try:
                self.connect()
                if first:   # everything already published counts as seen
                    self.collect(self.holdings())
                    self.save()
                    first = False
                    log.info("watching %d watchlist stocks + your holdings + market news every %d min "
                             "(headlines up to %d min old count as new)", len(load_watchlist()), self.every, self.fresh_min)
                started = time.time()
                if self.cycle() == "closed":
                    self.sleep(300)
                else:
                    self.sleep(max(1, self.every * 60 - (time.time() - started)))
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
    ap.add_argument("--client-id", type=int, default=22)
    ap.add_argument("--llm", choices=list(news_filter.PROVIDERS), default="openrouter")
    ap.add_argument("--check-minutes", type=int, default=CHECK_MINUTES, help="how often to check the news (minutes)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(paths.logfile("news_suggester.log"), encoding="utf-8")])
    loaded = news_filter.load_dotenv(HERE.parent)
    if loaded:
        log.info("loaded from .env: %s", ", ".join(loaded))
    try:
        Suggester(args).run()
    except KeyboardInterrupt:
        log.info("stopped by user")


if __name__ == "__main__":
    main()
