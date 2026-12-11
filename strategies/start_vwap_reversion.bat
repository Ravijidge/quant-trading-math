@echo off
REM Pattern trader with the VWAP mean reversion strategy (instead of momentum). PAPER orders.
REM Fades calm moves that stretched far from VWAP, only in regular US hours (8:30 PM - 2:00 AM IST),
REM skips stocks with news in the last hour, exits at VWAP / 1% stop / 60 min / 3:55 PM ET.
REM Run this OR start_pattern_trader.bat, not both: they share the same positions and records.
REM Keep start_suggester.bat running: its rated headlines tell this bot which stocks to leave alone.

cd /d "%~dp0.."
call .venv\Scripts\activate.bat
python strategies\pattern_trader.py --trade --strategy reversion %*
pause
