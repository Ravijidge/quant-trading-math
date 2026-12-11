@echo off
REM Always-on intraday momentum bot (QQQ) + LLM news filter. Places PAPER orders. Leave open; Ctrl+C to stop.
REM The bot refuses to run unless the Gateway account is a paper account (DU...).
REM Which LLM rates the news: claude, gemini, groq, openrouter or ollama (see strategies\news_filter.py for keys)
set LLM=openrouter

cd /d "%~dp0.."
call .venv\Scripts\activate.bat
python strategies\intraday_momentum_bot.py --trade --news-filter --llm %LLM% %*
pause
