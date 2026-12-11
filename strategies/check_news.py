"""Check that IBKR news reaches the bot (and optionally that Claude can rate it). Places NO orders.

    python strategies\\check_news.py           # news providers + latest headlines
    python strategies\\check_news.py --rate    # ... and ask Claude for a test rating (one small API call)
    python strategies\\check_news.py --rate --llm gemini   # ... or Gemini

Connects to IB Gateway with its own client id (20, read-only), so it runs alongside the bot.
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import news_filter as N  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=4002)
ap.add_argument("--hours", type=int, default=24, help="look back this many hours")
ap.add_argument("--rate", action="store_true", help="also ask the LLM to rate the headlines")
ap.add_argument("--llm", choices=list(N.PROVIDERS), default="claude")
args = ap.parse_args()

from ib_async import IB  # noqa: E402

N.load_dotenv(Path(__file__).parent.parent)

ib = IB()
ib.connect("127.0.0.1", args.port, clientId=20, timeout=20, readonly=True)
try:
    providers = ib.reqNewsProviders()
    codes = [p.code for p in providers]
    print("News providers available to the API:", ", ".join(f"{p.code} ({p.name})" for p in providers) or "NONE")
    missing = [c for c in N.FREE_PROVIDERS if c not in codes]
    if missing:
        print(f"  Not enabled: {', '.join(missing)} -> IB Gateway: Global Configuration > API > News Configuration")
    end = dt.datetime.now(dt.timezone.utc)
    heads = N.fetch_headlines(ib, end - dt.timedelta(hours=args.hours), end)
    print(f"\n{len(heads)} headlines in the last {args.hours}h for {', '.join(N.NEWS_SYMBOLS)}:")
    for t, prov, sym, text in heads[:15]:
        print(f"  {t:%m-%d %H:%M} UTC  {sym:5s} {prov:8s} {text[:110]}")
    if args.rate:
        key = N.load_api_key(Path(__file__).parent.parent, args.llm)
        print(f"\n{args.llm} key:", "found" if key else ("not needed" if not N.KEY_NAMES[args.llm] else "NOT FOUND"))
        import os
        print("model setting (NEWS_LLM_MODEL):", os.environ.get("NEWS_LLM_MODEL") or "default")
        v = N.rate_day(heads, +1, key, provider=args.llm)
        print(f"{args.llm} rating (for a LONG trade): {v['rating']}  conf {v['confidence']}  | {v['reason']}"
              + f"\n  answered by: {v['model']}" + (f"\n  retries: {v['retries']}" if v.get("retries") else "")
              + (f"\n  error: {v['error']}" if v["error"] else ""))
finally:
    ib.disconnect()
