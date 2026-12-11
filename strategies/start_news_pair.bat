@echo off
REM Starts both news bots, each in its own window: the suggester (news -> suggestions) and the pattern trader.
REM Stop either one with Ctrl+C in its window. Do not run the QQQ bot at the same time.
start "News suggester" cmd /k "%~dp0start_suggester.bat"
start "Pattern trader" cmd /k "%~dp0start_pattern_trader.bat"
