"""Where every bot keeps its files.

    strategies/records/  SOURCE OF TRUTH: suggestions, AI ratings, decisions, trades (never delete casually)
    strategies/logs/     activity diaries (*.log) -- safe to delete
    strategies/state/    bot memory between restarts (*_state.json) -- delete only with the bot stopped

migrate() moves files left in strategies/ by older versions into these folders. Each bot calls it at startup.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).parent
RECORDS = HERE / "records"
LOGS = HERE / "logs"
STATE_DIR = HERE / "state"

RECORD_FILES = ("suggestions.jsonl", "suggester_ratings.jsonl", "pattern_decisions.jsonl", "pattern_trades_log.csv",
                "news_trades_log.csv", "news_ratings.jsonl", "news_log.jsonl", "intraday_momentum_log.csv",
                "intraday_momentum_log_v2.csv", "regime_bot_log.csv", "rsi2_bot_log.csv", "pnl_log.csv", "orders.jsonl")
STATE_FILES = ("suggester_state.json", "pattern_trader_state.json", "news_trader_state.json")
LOG_FILES = ("news_suggester.log", "pattern_trader.log", "news_trader_bot.log", "intraday_momentum_bot.log")


def to_json(obj, **kw) -> str:
    """json.dumps that also accepts IBKR Decimals, numpy numbers and dates (never crashes on a number type)."""
    def default(o):
        try:
            return float(o)
        except (TypeError, ValueError):
            return str(o)
    return json.dumps(obj, default=default, **kw)


def record(name: str) -> Path:
    return RECORDS / name


def state(name: str) -> Path:
    return STATE_DIR / name


def logfile(name: str) -> Path:
    return LOGS / name


def migrate(base: Path = HERE) -> list[str]:
    """Create the folders and move old top-level files into them. Never overwrites. Returns what moved."""
    moved = []
    for folder, names in ((base / "records", RECORD_FILES), (base / "state", STATE_FILES), (base / "logs", LOG_FILES)):
        folder.mkdir(exist_ok=True)
        for n in names:
            old, new = base / n, folder / n
            if old.exists() and not new.exists():
                try:
                    os.replace(old, new)
                    moved.append(f"{n} -> {folder.name}/")
                except OSError:      # e.g. another bot still has it open on Windows: leave it, try next start
                    pass
    return moved


migrate()
