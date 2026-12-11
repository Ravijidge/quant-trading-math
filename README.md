# Quant Trading Math + Paper-Trading Bots

This project has two parts:

1. **`qtmath`, the math library (original project).** It covers the core math behind quant trading: 10 levels,
   50 formulas, 152 tested Python functions, a strategy checker (`qtmath-check`) and an MCP server.
   Written by **51bodila** under the MIT license. Its full original README is in
   **[README_qtmath.md](README_qtmath.md)**.
2. **`strategies/`, my algorithms and trading bots (added on top).** These are backtests and bots that trade an
   **Interactive Brokers paper account** through IB Gateway. Some use an AI model (LLM) to read news, and all
   trading decisions are made by plain, testable code.

> **Paper trading only, and an experiment.** Every bot refuses to run unless the connected IBKR account is a
> paper account (ID starting with `DU`). None of these strategies has shown a proven edge yet: the backtests
> below are short, and the AI news ideas can't be backtested honestly. Nothing here is financial advice.

---

## How the pieces fit

```mermaid
flowchart LR
    IB[(IB Gateway<br/>paper account)] -- news headlines --> SUG[news_suggester.py<br/>AI rates news]
    SUG -- BUY / SELL / EXIT<br/>+ AI entry limit --> REC[(records/<br/>suggestions.jsonl)]
    REC --> PT[pattern_trader.py<br/>pure code]
    IB -- prices, 1-min bars --> PT
    PT -- paper orders --> IB
    PT --> LOG[(records/<br/>orders, trades, P&L)]
    QM[qtmath library] -. VWAP, Sharpe,<br/>backtest checks .-> PT
```

| Part | Who wrote it | Where |
|---|---|---|
| Math library, tests, level guides, MCP server, `qtmath-check` | Original author (51bodila) | `qtmath/`, `tests/`, `levels/`, `data/`, `examples/`, `skills/`, `README_qtmath.md` |
| Strategies, backtests, bots, records | Added in this project | `strategies/` |

---

## Part 1: the `qtmath` library (original)

```python
import qtmath as qm
qm.kelly_fraction(p=0.55, b=1.0)                               # 0.10
qm.black_scholes_call(S=100, K=100, r=0.05, sigma=0.2, T=1)    # 10.45
qm.sharpe_t_stat(0.2, 36)                                      # 1.2
```

```powershell
qtmath-check my_returns.csv --trials 50    # is this strategy's Sharpe real, or luck?
```

The bots use it for VWAP (Level 9), the regime model (Level 10 hidden Markov model), backtest bias checks and
`qtmath-check` scoring. Details, formulas and the MCP setup are in **[README_qtmath.md](README_qtmath.md)**.

---

## Part 2: my algorithms and bots (`strategies/`)

### The bots

| Bot | Trades | How it decides | Uses AI? | Launcher |
|---|---|---|---|---|
| **`news_suggester.py`** | Nothing (writes suggestions) | Every `CHECK_MINUTES` (default 5): new headlines for the watchlist, your holdings and market news. The AI names the stock and rates direction, impact and confidence; rules turn that into BUY / SELL / EXIT. For BUY / SELL, a second AI call sets the **entry price limit** from the price data. | Yes | `start_suggester.bat` |
| **`pattern_trader.py`** | Watchlist / suggested stocks | Acts on suggestions only when the 1-minute chart confirms (price on the right side of VWAP, 15-minute move, at least 1.5x volume) and within the AI's price limit. Also takes **pattern-only** trades on a stricter pattern (2x volume, at least 0.3% move) in up to `PATTERN_SLOTS` slots; news has priority. | No | `start_pattern_trader.bat` |
| `pattern_trader.py --strategy reversion` | Watchlist | **VWAP mean reversion** instead of momentum: fades a calm move that stretched far from the session VWAP (at least 2 standard deviations and 0.4%, volume under 2x normal, last bar turning back), only 10:00–15:30 ET, and skips stocks with a rated headline in the last hour. Exits at VWAP, a 1% stop, 60 minutes, or 15:55 ET. Run it **instead of** the momentum pattern trader. Rules in `vwap_reversion.py`. | No | `start_vwap_reversion.bat` |
| `intraday_momentum_bot.py` | QQQ, one trade a day | Morning direction at 10:00 ET decides long or short; enters at 15:00 ET and exits at the 16:00 close. An optional AI news filter can halve or skip the day. | Optional (1 call/day) | `start_intraday_bot.bat` |
| `regime_bot.py` | SPY, daily | Hidden Markov model (qtmath Level 10): hold SPY in calm markets, cash in turbulent ones. | No | `run_bot.bat` |
| `rsi2_bot.py` | VOO, daily | RSI-2 mean reversion on SPY: buy sharp dips in an uptrend, sell on the bounce. | No | `run_bot.bat` |

The **suggester + pattern trader** pair is the main setup. Run it **or** one of the other bots, not several
setups at once. The QQQ bot can technically run beside the pair, because they trade different instruments.

### Rules every news-pair trade follows (`trading_rules.py`)

- 10% of the account per trade, at most 3 open positions, one entry per stock per day, never QQQ
- exits at a **-2% stop**, a **+4% target**, or after **2 hours**, whichever comes first
- everything closed by **19:50 New York time** (before the exchange's daily 20:00-21:00 break) and before the weekend
- markets traded: US stocks, all 23 trading hours (Nasdaq 23/5); holidays and half-days respected

### Safety features

- **Paper only:** refuses any account whose ID doesn't start with `DU`.
- **Real-time prices only for new trades:** the pattern trader and the QQQ bot open a trade only when IBKR
  sends that stock's prices in real time. On delayed prices (Warning 10167) they skip the entry and say why in
  the log and records; open positions are still managed and closed.
- **You can close positions by hand** (TWS, the app, Client Portal). The pattern trader notices within a minute,
  writes the trade to `pattern_trades_log.csv` and `orders.jsonl` at IBKR's actual fill price (marked "closed
  outside the bot"), counts it in realized P&L and doesn't re-enter that stock the same day; a partial close is
  recorded and the rest stays managed. The QQQ bot cancels its market-on-close order (which would otherwise open
  a new position), records the exit and leaves QQQ alone for the rest of the day; after a partial close it
  re-sizes the close order. Don't close QQQ by hand after 15:49 ET (1:19 AM IST): the close order can't be
  cancelled then, so the bot will flatten the reverse position it opens at 16:05 ET.
- **IBKR is the source of truth:** the bot checks its positions against IBKR at startup and every minute, adopts
  positions it didn't know about, forgets ones that are gone, and never sends an exit for a position that no
  longer exists.
- **Partial fills** are tracked with the real share count; a partial exit retries the rest the next minute.
- **The AI never places orders.** It only rates news and suggests a price limit. Code checks every AI answer;
  if the AI fails or answers unclearly, there's no trade.
- **Crash recovery:** an unexpected error is logged, memory is saved, IBKR is re-checked, and the bot carries on.
- **Data outages:** if IBKR's data service stops answering, the bots skip that minute and retry, without piling up
  60-second timeouts.

---

## Setup (Windows)

**You need:** Python 3.10+, an IBKR account with a **paper trading** login, and **IB Gateway**.

1. **IB Gateway:** log in with your **paper** username, then:
   - Configure → Settings → API → Settings: socket port **4002**, untick **Read-Only API**
   - Global Configuration → API → **News Configuration**: enable the free providers **BRFG**, **BRFUPDN**, **DJNL**
   - Optional, for real-time prices: in Client Portal (live login), Settings → Account Settings → Paper Trading
     Account → share real-time market data with the paper account
2. **Python environment** (in the project folder):
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -e ".[dev]" ib_async
   pip install anthropic google-genai     # only if you use Claude or Gemini
   ```
3. **AI key:** copy `.env.example` to `.env` and fill in the key for the LLM you use. **OpenRouter** (free
   models) is the default; Claude, Gemini, Groq, Hugging Face and a local Ollama model also work. `.env` is in
   `.gitignore`.
4. **Check news and AI work** (places no orders):
   ```powershell
   python strategies\check_news.py --rate --llm openrouter
   ```

## Running

```powershell
.\strategies\start_suggester.bat         # window 1: news -> suggestions (AI)
.\strategies\start_pattern_trader.bat    # window 2: suggestions + patterns -> paper trades
#   or, instead of window 2:
.\strategies\start_vwap_reversion.bat    # window 2: VWAP mean reversion (news only blocks fading)
```

Backtest the reversion strategy first (read-only, no orders; 1-minute bars are saved in `strategies/data/`):

```powershell
.\strategies\backtest_vwap_reversion.bat  # last 20 trading days of the watchlist, several stretch levels
```

Stop any bot with **Ctrl+C**. Restarting is safe: the bot resumes its positions from IBKR.

### Settings

| Setting | Where | Default |
|---|---|---|
| Stocks to watch | `strategies/watchlist.txt` (one ticker per line) | 21: big tech, semiconductors, cybersecurity |
| Which LLM | `set LLM=` in `start_suggester.bat` / `start_intraday_bot.bat` | `openrouter` |
| Pinned AI model | `NEWS_LLM_MODEL=` in `.env` | provider default |
| News check interval | `set CHECK_MINUTES=` in `start_suggester.bat` | 5 |
| Pattern-only slots | `set PATTERN_SLOTS=` in `start_pattern_trader.bat` (0 = off) | 1 |
| Size, stops, targets, hold time | `strategies/trading_rules.py` | 10%, -2%, +4%, 2 h |

Restart the bot after changing a setting.

---

## Records: the source of truth

| Folder | Contents |
|---|---|
| **`strategies/records/`** | **Keep these.** `suggestions.jsonl` (every suggestion with its AI price limit), `suggester_ratings.jsonl` (every headline the AI rated), `pattern_decisions.jsonl` (what happened to each suggestion and why), **`orders.jsonl`** (every order, fill, commission, cancel and final status, timestamped), `pattern_trades_log.csv` (closed trades with P&L, labelled `news` or `pattern-only`), `pnl_log.csv` (positions and P&L after every run), and the other bots' trade records |
| `strategies/logs/` | Activity diaries (`*.log`). Safe to delete. |
| `strategies/state/` | Bot memory between restarts. Delete only with the bot stopped. |

---

## Research results (honest summary)

All tested on data the strategy wasn't fitted on, with trading costs. Full tables are in
[strategies/README.md](strategies/README.md).

| Strategy | Period | Yearly return | Sharpe | Max drawdown |
|---|---|---|---|---|
| SPY buy & hold (benchmark) | Mar 2024 – Dec 2026 | 12.0% | 0.77 | 19.0% |
| RSI-2 mean reversion | same | 8.5% | 1.28 | 6.9% |
| Trend (SPY above its 200-day average) | same | 9.8% | 0.83 | 10.2% |
| HMM regime filter | same | 6.7% | 0.60 | 10.2% |
| QQQ intraday momentum (last hour) | Feb – Dec 2026 | 0.2% | 0.07 | 5.5% |
| QQQ overnight drift | 5 years | −16.7% (+7.2% before costs) | −1.19 | 59.2% |

None beats simply holding the index on return. After counting every strategy tried, `qtmath-check` rates them
all "no evidence of edge". The news bots can only be judged by forward paper trading: compare `news` against
`pattern-only` trades in `pattern_trades_log.csv` after a few weeks.

---

## Tests

```powershell
python -m pytest tests -q        # qtmath library: 226 tests
python -m pytest strategies -q   # bots and rules: 96 tests (fake IBKR, fake AI, no network)
```

## Credits and license

- `qtmath` library, tests, level guides and MCP server: © **51bodila**, MIT license (see [LICENSE](LICENSE)).
  Original README: [README_qtmath.md](README_qtmath.md).
- `strategies/` (backtests, bots, records): added in this fork, under the same MIT license.
- Trading through Interactive Brokers' TWS API via [`ib_async`](https://github.com/ib-api-reloaded/ib_async).
