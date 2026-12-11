@echo off
REM Backtest VWAP mean reversion on the watchlist with 1-min bars from IB Gateway (read-only, no orders).
REM DAYS = how many past trading days. Bars are saved, so reruns are fast.
set DAYS=20

cd /d "%~dp0.."
call .venv\Scripts\activate.bat
python strategies\backtest_vwap_reversion.py --days %DAYS% %*
pause
