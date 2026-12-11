@echo off
REM Daily paper-trading bot. Runs ONE bot only.
REM Needs IB Gateway running, logged in to the PAPER account, Read-Only API unticked.
REM To switch bots: change BOT below to regime_bot (trades SPY) or rsi2_bot (trades VOO).
REM Before switching, close the old bot's position in IBKR so nothing is left behind.
set BOT=rsi2_bot

cd /d "%~dp0.."
call .venv\Scripts\activate.bat
echo ===== %date% %time% %BOT% >> strategies\%BOT%_output.log
python strategies\%BOT%.py --trade >> strategies\%BOT%_output.log 2>&1
