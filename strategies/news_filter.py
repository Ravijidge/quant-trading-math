"""LLM news filter: Claude reads today's headlines and rates the news risk for the intraday QQQ trade.

The LLM only RATES. The algorithm decides: rating -> position size multiplier
    normal  -> 1.0   (trade as usual)
    cautious-> 0.5   (half size)
    avoid   -> 0.0   (skip today)
If anything fails (no API key, no headlines, API error, unreadable answer) the rating is "normal",
so the bot behaves exactly like the plain strategy and the failure is logged.

News: IBKR's free API providers (BRFG, BRFUPDN, DJNL), enabled in IB Gateway's API news settings.
LLM (bot flag --llm), keys from the environment or a .env file in the project folder:
  claude      ANTHROPIC_API_KEY                 (paid, console.anthropic.com)
  gemini      GEMINI_API_KEY or GOOGLE_API_KEY  (free tier in Google AI Studio)
  groq        GROQ_API_KEY                      (free tier, console.groq.com)
  openrouter  OPENROUTER_API_KEY                (free models, openrouter.ai)
  huggingface HF_TOKEN                          (free monthly quota, huggingface.co/settings/tokens)
  ollama      no key                            (free, runs on your own PC: ollama.com)
Override the model with NEWS_LLM_MODEL (e.g. NEWS_LLM_MODEL=qwen3:8b for Ollama).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

MODEL = "claude-sonnet-5-5"
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_FALLBACK = "gemini-3.1-flash-lite"   # lighter model, tried if the main one stays overloaded
RETRY_WAITS = (5, 20)                       # seconds between attempts on 429 / 500 / 503 (busy) errors
_BUSY = re.compile(r"\b(429|500|502|503|504)\b|UNAVAILABLE|overloaded|high demand|RESOURCE_EXHAUSTED", re.I)
KEY_NAMES = {"claude": ("ANTHROPIC_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
             "groq": ("GROQ_API_KEY",), "openrouter": ("OPENROUTER_API_KEY",),
             "huggingface": ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"), "ollama": ()}
# OpenAI-compatible providers: (base URL, default model)
OPENAI_COMPAT = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "openrouter/free"),
    "huggingface": ("https://router.huggingface.co/v1", "openai/gpt-oss-120b"),
    "ollama": ("http://localhost:11434/v1", "qwen3:8b"),
}
PROVIDERS = ("claude", "gemini", "groq", "openrouter", "huggingface", "ollama")
FREE_PROVIDERS = ("BRFG", "BRFUPDN", "DJNL")
NEWS_SYMBOLS = ("QQQ", "SPY", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA")
SIZE = {"normal": 1.0, "cautious": 0.5, "avoid": 0.0}
MAX_HEADLINES = 80

SYSTEM = """You are a news-risk filter for a simple intraday trading rule on QQQ (Nasdaq-100 ETF).
The rule holds QQQ from 15:00 to the 16:00 close (New York time) in the direction of the morning move.
You do NOT predict prices and you do NOT choose trades. You only rate how risky today's news makes holding
that position in the final hour, using ONLY the headlines given.

Ratings:
- "normal": nothing unusual; ordinary company/analyst news.
- "cautious": meaningful event risk around the final hour (e.g. a Fed speaker, a major index constituent
  reporting after the close, escalating geopolitical headlines), or headlines that clearly contradict the
  trade direction in a market-moving way.
- "avoid": a scheduled market-moving event during 15:00-16:00, breaking news that is moving the whole market,
  or extreme uncertainty.
When in doubt between two ratings, pick the milder one; most days are "normal".

Answer with JSON only, no other text:
{"rating": "normal|cautious|avoid", "confidence": 0.0-1.0, "reason": "<one sentence>",
 "key_headlines": ["<up to 3 headlines that drove the rating>"]}"""

_META = re.compile(r"^\{[^}]*\}!?\s*")  # IBKR headlines can start with a {A:...:K:...} metadata block


def load_dotenv(project_dir: Path) -> list[str]:
    """Load KEY=VALUE lines from <project>/.env into the environment (system variables win). Returns names loaded."""
    env, loaded = project_dir / ".env", []
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v
                loaded.append(k)
    return loaded


def load_api_key(project_dir: Path, provider: str = "claude") -> str | None:
    names = KEY_NAMES[provider]
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    env = project_dir / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            k, _, v = line.partition("=")
            if k.strip() in names and v.strip():
                return v.strip().strip('"').strip("'")
    return None


def clean(headline: str) -> str:
    return _META.sub("", headline or "").strip()


def fetch_headlines(ib, start, end, symbols=NEWS_SYMBOLS, per_symbol=20):
    """Headlines from IBKR between start and end (tz-aware datetimes). Returns [(time, provider, symbol, text)]."""
    from ib_async import Stock
    available = [p.code for p in ib.reqNewsProviders()]
    codes = [c for c in FREE_PROVIDERS if c in available] or available
    if not codes:
        return []
    seen, out = set(), []
    for sym in symbols:
        c = Stock(sym, "SMART", "USD")
        if not ib.qualifyContracts(c):
            continue
        for n in ib.reqHistoricalNews(c.conId, "+".join(codes), start, end, per_symbol) or []:
            text = clean(n.headline)
            if text and text.lower() not in seen:
                seen.add(text.lower())
                out.append((n.time, n.providerCode, sym, text))
    out.sort(key=lambda x: x[0], reverse=True)
    return out[:MAX_HEADLINES]


def parse_verdict(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    try:
        v = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        v = None
    if v is None:
        words = set(re.findall(r"\b(normal|cautious|avoid)\b", text.lower()))
        if len(words) == 1:   # plain-word answer like "Rating: cautious" -- accept only if unambiguous
            return {"rating": words.pop(), "confidence": 0.0, "reason": text.strip()[:300], "key_headlines": []}
        raise ValueError(f"no JSON in answer: {text.strip()[:150]!r}")
    rating = str(v.get("rating", "")).lower().strip()
    if rating not in SIZE:
        raise ValueError(f"unknown rating {rating!r}")
    return {"rating": rating, "confidence": float(v.get("confidence", 0) or 0),
            "reason": str(v.get("reason", ""))[:300], "key_headlines": list(v.get("key_headlines", []))[:3]}


def _gemini_text(client, model, user, system=SYSTEM, max_tokens=2048):
    from google.genai import types
    resp = client.models.generate_content(
        model=model, contents=user,
        config=types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json",
                                           thinking_config=types.ThinkingConfig(thinking_level="low"),
                                           max_output_tokens=max_tokens))
    return resp.text or ""


def _http_post(url, headers, payload, timeout=60):
    """POST JSON, return parsed JSON. HTTP errors become RuntimeError('<code> <body>') so retries can see 429/503."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{e.code} {e.read().decode(errors='replace')[:300]}") from None


def _openai_compat_text(provider, api_key, model, user, system=SYSTEM, max_tokens=3000):
    base, _ = OPENAI_COMPAT[provider]
    headers = {"Authorization": f"Bearer {api_key or 'ollama'}"}
    data = _http_post(f"{base}/chat/completions", headers, {
        "model": model, "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        timeout=180 if provider == "ollama" else 60)   # a local model can be slow on first load
    if data.get("error"):
        raise RuntimeError(str(data["error"])[:300])
    text = data["choices"][0]["message"].get("content") or ""
    return text, data.get("model") or model


def _with_retries(call, models, sleep):
    """Try each model; retry 'busy' errors with pauses. Returns (text, model_used, notes). Raises the last error."""
    notes, last = [], None
    for m in models:
        for i in range(len(RETRY_WAITS) + 1):
            try:
                return call(m), m, notes
            except Exception as e:
                last = e
                busy = bool(_BUSY.search(str(e))) or isinstance(e, ValueError)   # unreadable answer: ask again
                if "402" in str(e) or "depleted" in str(e).lower():
                    raise                       # billing problem: retrying won't help
                notes.append(f"{m} attempt {i + 1}: {type(e).__name__}")
                if not busy:
                    break                       # not a busy error: move on to the next model
                if i < len(RETRY_WAITS):
                    sleep(RETRY_WAITS[i])
    raise last


def default_model(provider):
    return os.environ.get("NEWS_LLM_MODEL") or ({"claude": MODEL, "gemini": GEMINI_MODEL}.get(provider)
                                                 or OPENAI_COMPAT[provider][1])


def ask_llm(system, user, parse, provider, api_key, client=None, model=None, sleep=None, max_tokens=3000):
    """Send one prompt to the chosen LLM and parse its answer. Returns (parsed, model_used, retry_notes).
    Busy errors and unreadable answers are retried (not for Claude, whose SDK retries itself). Raises on failure."""
    import time
    sleep = sleep or time.sleep
    model = model or default_model(provider)
    if provider in OPENAI_COMPAT:
        def attempt(m):
            text, answered_by = _openai_compat_text(provider, api_key, m, user, system, max_tokens)
            try:
                return parse(text), answered_by
            except ValueError as e:
                raise ValueError(f"{e} (model {answered_by})") from None
        (parsed, answered_by), _, notes = _with_retries(attempt, [model], sleep)
        return parsed, answered_by, notes
    if provider == "gemini":
        if client is None:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))  # ms
        models = [model] + ([GEMINI_FALLBACK] if model != GEMINI_FALLBACK else [])
        return _with_retries(lambda m: parse(_gemini_text(client, m, user, system, max_tokens)), models, sleep)
    if client is None:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key, timeout=60, max_retries=2)
    msg = client.messages.create(model=model, max_tokens=min(max_tokens, 2000), system=system,
                                 messages=[{"role": "user", "content": user}])
    return parse("".join(getattr(b, "text", "") for b in msg.content)), model, []


def rate_day(headlines, direction: int, api_key: str | None, client=None, model=None, provider="claude",
             sleep=None) -> dict:
    """Ask the LLM for today's news-risk rating. Never raises: falls back to 'normal' with an 'error' field."""
    if provider not in PROVIDERS:
        provider = "claude"
    model = model or default_model(provider)
    base = {"rating": "normal", "confidence": 0.0, "reason": "", "key_headlines": [], "error": "",
            "n_headlines": len(headlines), "model": model}
    if not headlines:
        return {**base, "error": "no headlines"}
    if client is None and not api_key and KEY_NAMES[provider]:
        return {**base, "error": f"no {' / '.join(KEY_NAMES[provider])}"}
    side = "LONG" if direction > 0 else "SHORT"
    lines = "\n".join(f"- [{t:%Y-%m-%d %H:%M} UTC] ({sym}, {prov}) {text}" for t, prov, sym, text in headlines)
    user = f"Planned trade today: {side} QQQ from 15:00 to the 16:00 close.\n\nHeadlines since the previous close:\n{lines}"
    try:  # imports happen inside ask_llm: a missing library falls back to "normal" instead of crashing
        verdict, used, notes = ask_llm(SYSTEM, user, parse_verdict, provider, api_key, client, model, sleep,
                                       max_tokens=400 if provider == "claude" else 3000)
        v = {**base, **verdict, "model": used}
        if notes:
            v["retries"] = "; ".join(notes)
        return v
    except Exception as e:  # network, auth, rate limit, bad JSON ...
        return {**base, "error": f"{type(e).__name__}: {e}"[:300]}
