@echo off
REM Bot 1 of 2: news suggester. Reads news and writes strategies\records\suggestions.jsonl. Never places orders.
REM Which LLM rates the news: claude, gemini, groq, openrouter, huggingface or ollama
set LLM=openrouter
REM How often to check the news, in minutes (1 = every minute). Each check with new headlines uses one AI call.
set CHECK_MINUTES=5

cd /d "%~dp0.."
call .venv\Scripts\activate.bat
python strategies\news_suggester.py --llm %LLM% --check-minutes %CHECK_MINUTES% %*
pause
