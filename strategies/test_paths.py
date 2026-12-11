"""Tests for paths.migrate(): old top-level files move into records/, state/ and logs/, never overwriting."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paths  # noqa: E402


def test_migrate_moves_files_once_and_never_overwrites(tmp_path):
    (tmp_path / "suggestions.jsonl").write_text("old-sug")
    (tmp_path / "pattern_trader_state.json").write_text("{}")
    (tmp_path / "news_suggester.log").write_text("log")
    (tmp_path / "regime_bot_log.csv").write_text("a,b")
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "regime_bot_log.csv").write_text("newer")      # already migrated: keep both, don't clobber
    moved = paths.migrate(tmp_path)
    assert sorted(moved) == sorted(["suggestions.jsonl -> records/", "pattern_trader_state.json -> state/",
                                    "news_suggester.log -> logs/"])
    assert (tmp_path / "records" / "suggestions.jsonl").read_text() == "old-sug"
    assert (tmp_path / "records" / "regime_bot_log.csv").read_text() == "newer"
    assert (tmp_path / "regime_bot_log.csv").exists()
    assert paths.migrate(tmp_path) == []


def test_bots_use_the_folders():
    import news_suggester as S, pattern_trader as P, intraday_momentum_bot as M
    assert S.SUGGESTIONS == P.SUGGESTIONS == paths.RECORDS / "suggestions.jsonl"
    for f in (S.RATINGS, P.TRADES_CSV, P.DECISIONS, P.PNL_CSV, P.ORDERS, M.LOG_CSV, M.NEWS_LOG):
        assert f.parent == paths.RECORDS
    for f in (S.STATE, P.STATE):
        assert f.parent == paths.STATE_DIR
