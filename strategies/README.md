# Strategies

Built on the `qtmath` library in this repo.

| File | What it does |
|---|---|
| `backtest_more.py` | Five classic rule-based strategies (trend, RSI-2, momentum, inverse-vol, vol target). |
| `backtest.py` | Walk-forward backtest of the HMM regime filter on SPY and KO/PEP pairs trading (5 bp costs). |
| `rsi2_bot.py` | Daily RSI-2 mean-reversion bot: signal on SPY, trades VOO (so it never mixes with regime_bot's SPY). Paper accounts only. |
| `run_bot.bat` | Windows launcher that runs ONE bot with `--trade` (set `BOT=` at the top; default `rsi2_bot`). Schedule it in Task Scheduler. |
| `intraday_momentum_bot.py` | Always-on QQQ bot (experiment): 10:00 ET signal, enters 15:00 ET, exits at the 16:00 close (MOC), 1% safety stop. Start with `start_intraday_bot.bat` (places paper orders). |
| `watchlist.txt` | The news bot's stocks, one ticker per line (`#` for comments). Edit and restart the bot. |
| `trading_rules.py` | Rules shared by the suggester and the pattern trader: position size (10%), max 3 open, -2% stop, +4% target, 2-hour limit, flat before 19:50 ET, watchlist loading, market hours. |
| `news_suggester.py` | **Bot 1 of the news pair.** Every 5 minutes (setting `CHECK_MINUTES`): new headlines for the watchlist, your holdings and top market news; the AI names the stock and rates it; rules write BUY / SELL / EXIT suggestions to `suggestions.jsonl`. Never trades. |
| `pattern_trader.py` | **Bot 2 of the news pair.** Acts on suggestions only when the price pattern confirms (momentum: VWAP side, 15-min move, 1.5x volume) within 30 min; EXIT suggestions close at once; also pattern-only trades (stricter pattern, 1 slot by default, news has priority); manages stops/targets. |
| `vwap_reversion.py` | VWAP mean reversion rules (signal, exits, backtest simulator). Used by `pattern_trader.py --strategy reversion` (`start_vwap_reversion.bat`) and `backtest_vwap_reversion.py` (`backtest_vwap_reversion.bat`). |
| `start_news_pair.bat` | Starts both news bots in their own windows (or use `start_suggester.bat` / `start_pattern_trader.bat`). |
| `test_news_pair.py` | Offline tests of both bots and the headline -> suggestion -> trade path. |
| `news_filter.py` | LLM news filter (Claude, Gemini, Groq, OpenRouter, Hugging Face or local Ollama): the LLM rates the day's IBKR headlines normal / cautious / avoid; the bot trades full / half / no size. Fails safe to "normal". |
| `backtest_intraday.py` | Backtests of 4 intraday/overnight QQQ strategies (hourly + daily IBKR data). |
| `test_intraday_bot.py` | Offline tests of the intraday bot against a simulated IBKR (`python -m pytest strategies -q`). |
| `regime_bot.py` | Daily trading bot for the SPY regime filter. Connects to IB Gateway/TWS (TWS API via `ib_async`), paper accounts only. |
| `*_returns.csv` | Daily returns from the backtest; score them with `qtmath-check`. |

## Backtest results

Tested on data each strategy had not been fitted on, 5 bp costs, cash earns 0%.
Earlier versions of this table missed the last 56 days (a bug, now fixed).

`backtest.py`, Dec 2023 – Dec 2026:

| Strategy | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| SPY buy & hold | 14.4% | 0.91 | 19.0% |
| HMM regime filter | 9.5% | 0.83 | 10.2% |
| KO/PEP pairs | -4.0% | -0.67 | 14.5% |

`backtest_more.py`, Mar 2024 – Dec 2026:

| Strategy | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| SPY buy & hold | 12.0% | 0.77 | 19.0% |
| HMM regime filter | 6.7% | 0.60 | 10.2% |
| Trend: SPY above 200-day average | 9.8% | 0.83 | 10.2% |
| Mean reversion: RSI-2 dips | 8.5% | 1.28 | 6.9% |
| Momentum rotation (SPY/QQQ/IWM/GLD/TLT) | 13.5% | 0.69 | 30.9% |
| Inverse-vol SPY/TLT/GLD | 8.6% | 0.85 | 11.2% |
| Vol target 15% on SPY | 9.4% | 0.73 | 15.2% |

After counting all 7 strategies tried, `qtmath-check` rates every one "no evidence of edge".
None beats buy & hold on return; several cut the worst drop roughly in half.

Intraday QQQ (`backtest_intraday.py`, costs 2 bp/side regular hours, 5 bp outside):

| Strategy | Data | CAGR | Sharpe |
|---|---|---|---|
| A Intraday momentum (last hour) | hourly, Feb–Dec 2026 | 0.2% | 0.07 |
| B Opening-hour breakout | hourly, Feb–Dec 2026 | -4.9% | -0.50 |
| C Overnight drift (close → open) | daily, 5y | -16.7% (+7.2% before costs) | -1.19 |
| D Day session only | daily, 5y | -7.2% | -0.29 |
| QQQ buy & hold | daily, 5y | 10.1% | 0.52 |

All "no evidence of edge" after 11 strategies tried. The intraday bot runs A as a paper experiment only.

## Intraday bot timing (India time, US winter)

Signal 8:30 PM IST, entry 1:30 AM IST, exit at the close 2:30 AM IST. Run only one bot at a time:
disable the "SPY Regime Bot" task in Task Scheduler while the intraday bot is running.

## LLM news filter (`--news-filter --llm claude|gemini|groq|openrouter|huggingface|ollama`, on in `start_intraday_bot.bat`)

At 14:50 ET (1:20 AM IST) the bot pulls headlines since the previous close for QQQ, SPY and the top Nasdaq stocks
from IBKR's free API news (BRFG, BRFUPDN, DJNL) and asks Claude for a rating. Claude only rates; the code decides:
normal = full size, cautious = half, avoid = skip. Any failure (no key, no headlines, API error) = normal.
Each day the CSV logs the bot's P&L and `plain_pnl_usd` (what the plain strategy would have made), so after a few
weeks you can see whether the filter helps. Full headlines and answers go to `news_log.jsonl`.

Choose the LLM with `set LLM=...` at the top of `start_intraday_bot.bat`:

| LLM | Cost | Key | Notes |
|---|---|---|---|
| claude | paid API | `ANTHROPIC_API_KEY` | `pip install anthropic` |
| gemini | free tier | `GEMINI_API_KEY` | `pip install google-genai`; project must have no billing linked |
| groq | free tier | `GROQ_API_KEY` | console.groq.com, no card; no extra package |
| openrouter | free models | `OPENROUTER_API_KEY` | openrouter.ai, uses the `openrouter/free` router; no extra package |
| huggingface | free monthly quota | `HF_TOKEN` | huggingface.co/settings/tokens (fine-grained, "Make calls to Inference Providers"); default model `openai/gpt-oss-120b` |
| ollama | free, local | none | install from ollama.com, then `ollama pull qwen3:8b`; nothing leaves your PC |

Override the model with `NEWS_LLM_MODEL`. Free tiers may use your prompts to improve their models; the bot only sends public headlines.

Claude: `pip install anthropic`, key `ANTHROPIC_API_KEY` (console.anthropic.com, billed separately from Claude plans).
Gemini: `pip install google-genai`, key `GEMINI_API_KEY` (Google AI Studio; free tier available, but free-tier
requests may be used by Google to improve its products; the bot only sends public headlines).
Keys can be system environment variables or lines in a `.env` file in the project folder;
in IB Gateway enable the free news providers under the API news settings. One LLM call per trading day. Test with `python strategies\\check_news.py --rate --llm <name>`.

## Folders

| Folder | What's in it | Delete? |
|---|---|---|
| `strategies/records/` | **Source of truth**: `suggestions.jsonl`, `suggester_ratings.jsonl`, `pattern_decisions.jsonl`, `pattern_trades_log.csv`, `pnl_log.csv`, **`orders.jsonl`**, and every other bot's trade/rating records | No -- this is your history |
| `strategies/logs/` | Activity diaries (`*.log`) | Safe to delete |
| `strategies/state/` | Bot memory between restarts (`*_state.json`) | Only with the bot stopped |

Files left in `strategies/` by older versions are moved into these folders automatically when a bot starts.

**`records/orders.jsonl`** -- the pattern trader's order ledger, one timestamped line per event:
`submitted` (side, qty, order type, limit, session, purpose), `fill` (IBKR execution id, exchange time, shares,
price -- recorded as IBKR reports it, so late fills after a cancel are captured), `commission`, `cancel_requested`,
`final` (status, filled quantity, average price), and `position_adopted` / `position_qty_fixed` /
`position_forgotten` when the every-minute check against IBKR corrects its memory. Partial fills are tracked with
the real share count; a partial exit keeps the rest open and retries next minute.

## News pair: suggester + pattern trader

**Bot 1, `news_suggester.py`** (never trades). Every minute, 23 hours a day, it gathers headlines published in the
last 10 minutes that it hasn't seen from: every stock in `watchlist.txt`, **every stock you currently hold**, and top
market news (IBKR's free BroadTape streams if your account gets them, plus headlines on SPY, DIA, IWM, SMH, SOXX,
CIBR). One batched AI call, which is also told what you hold, names the US stock each headline is about (any stock,
not only the watchlist) and rates direction, impact and confidence. Rules turn ratings into suggestions:

| Suggestion | When |
|---|---|
| BUY / SELL (new position) | impact high, confidence >= 0.7, you don't hold it |
| EXIT | you hold it and the news goes against you: impact medium or high, confidence >= 0.6 |

For BUY / SELL suggestions a **second, short AI call** sets the **entry limit**: it sees the price when the
headline came out, the price now, the move since, VWAP and the 30-minute range, and answers with the furthest
price still worth entering at -- or says the move is already priced in (then no suggestion). Code rejects a limit
more than 5% beyond the current price or on the wrong side of it, and makes no suggestion without price data.
EXIT suggestions get no limit (getting out shouldn't wait). Both AI calls count toward the daily cap.

Suggestions are appended to `records/suggestions.jsonl` and expire after 30 minutes. Each entry suggestion
includes `entry_limit`, `limit_reason`, `price_now`, `price_at_news` and `move_since_news_pct`. Every rating goes to
`suggester_ratings.jsonl`; at most 40 AI calls per day.

**Bot 2, `pattern_trader.py`** (paper orders). Every minute it reads new suggestions:
- EXIT (or any suggestion against a position it holds): closes the position at once.
- **AI entry limit:** while the price is beyond the suggestion's `entry_limit` it keeps waiting (the price may come
  back before expiry); entries are **limit orders at that price**, never market orders.
- BUY: waits until, on 1-minute bars, price is **above the session VWAP**, **up over the last 15 minutes**, and
  15-minute volume is **at least 1.5x** the average of the hour before. SELL needs the mirror image (then shorts).
  Not confirmed within 30 minutes -> expired.
- Then the usual rules: 10% of the account per trade, max 3 open, one entry per stock per day, -2% stop, +4% target,
  2 hours max, flat before 19:50 ET and the weekend, startup check against IBKR.
- **Pattern-only trades (no news).** It also scans the watchlist in rotation (7 stocks a minute, each about every
  3 minutes) for a stricter pattern: VWAP side, a 15-minute move of at least 0.3%, and at least 2x volume. These
  can use at most `PATTERN_SLOTS` positions (set at the top of `start_pattern_trader.bat`; default 1, 0 = off).
  **News keeps priority:** if all 3 slots are full when a news trade confirms, the oldest pattern-only position is
  closed ("bumped for news"). The `source` column of `pattern_trades_log.csv` says `news` or `pattern-only`, so you
  can compare the two after a few weeks.

Files: `pattern_trades_log.csv` (closed trades with headline and pattern numbers), `pattern_decisions.jsonl`
(what happened to every suggestion: entered, exited, expired, dropped and why), `pattern_trader.log`.
Start both with `start_news_pair.bat`. Note: EXIT suggestions can close any stock you hold that has bad news,
including ones the pair didn't open (except QQQ).

## VWAP mean reversion (`--strategy reversion`)

The opposite of the momentum pattern: when a stock drifts unusually far from its regular-hours VWAP on calm
volume and no news, bet on it drifting back.

* **Entry** (10:00–15:30 ET, regular hours only, one per stock per day, up to 3 positions): at least 2.0
  standard deviations and 0.4% from VWAP, last-15-minute volume at most 2x the session average, and the last
  1-minute bar already turned back toward VWAP. Stocks with any headline rated by the news suggester in the
  last 60 minutes are skipped (news moves are real; don't fade them). Real-time prices required, as always.
* **Exit:** price back at VWAP (target), 1% against the entry (stop), 60 minutes, or 15:55 ET.
* **News suggestions:** entries are dropped (recorded in `pattern_decisions.jsonl`), EXIT suggestions for held
  stocks still close them.
* Trades are marked `vwap-reversion` in `pattern_trades_log.csv`, so they can be compared with momentum trades.
* All numbers are at the top of `vwap_reversion.py`.

**Backtest first:** `backtest_vwap_reversion.bat` downloads 1-minute bars for the watchlist (read-only client
25, saved in `strategies/data/bars/`) and prints trades, win rate and average return per trade after costs for
stretch levels 1.5 / 2.0 / 2.5 / 3.0, plus per-stock results. Every trade goes to
`records/backtest_vwap_reversion_trades.csv`.

## Startup checks (run one bot at a time)

Each bot checks the IBKR account when it starts, so a crash, a restart or a manual change never leaves it confused:

| Found at startup | News bot | QQQ bot |
|---|---|---|
| Position in one of its own stocks it remembers | resumes stop/target/time rules | if its 16:00 close order is still pending: resumes (safety stop restarts, close order kept) |
| Position in its own stocks it does NOT remember | adopts it (entry = IBKR avg cost, 2h clock starts now) | no close order pending: sells it in regular hours |
| Remembered position that IBKR no longer has | forgets it, sends no order | - |
| Its own leftover unfilled orders | cancelled | cancelled (a close order with no position too) |
| Other positions / orders (other bots, manual) | logged as "NOT managed by this bot", left alone | same |

The news bot also re-checks IBKR before every exit order, so it can never flip a position you closed by hand.
Positions left by the bot you are NOT running are not managed by anyone: close them in IBKR or start that bot.

## Setup (Windows)

```powershell
cd C:\Users\of6cef\Documents\Personal\quant-trading-math
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]" ib_async anthropic google-genai
pytest -q                                  # 226 passed
python strategies\regime_bot.py            # dry run
python strategies\regime_bot.py --trade    # places the paper order
python strategies\rsi2_bot.py             # RSI-2 bot, dry run
```

IB Gateway: log in with your **paper** username, Configure > Settings > API > enable
"ActiveX and Socket Clients", port 4002. The bot refuses to run unless every account is a paper (DU...) account.

Schedule it daily with Task Scheduler at ~03:15 IST, Tue–Sat (after the US close), with Gateway running.

Not financial advice. The backtest is short and uses prices without dividends.

## Removed

`news_trader_bot.py` (the first single news bot, replaced by the suggester + pattern trader pair) was removed on
2026-12-11. Its past records stay in `records/` (`news_trades_log.csv`, `news_ratings.jsonl`) if it wrote any.
