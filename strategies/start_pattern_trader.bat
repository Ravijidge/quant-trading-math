@echo off
REM Bot 2 of 2: pattern trader. Trades news suggestions when the price pattern confirms, plus pattern-only
REM trades (no news, stricter pattern) in up to PATTERN_SLOTS of the 3 slots. News keeps priority. PAPER orders.
REM PATTERN_SLOTS: 0 = news trades only, 1 = default, 2 or 3 = more pattern-only trades
set PATTERN_SLOTS=2

cd /d "%~dp0.."
call .venv\Scripts\activate.bat
python strategies\pattern_trader.py --trade --pattern-slots %PATTERN_SLOTS% %*
pause
