@echo off
rem Start AOFOS (python main.py). Window stays open on error.
rem Log goes to its own window; the dialog window shows only the conversation (config LOG_CONFIG).
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
start "AOFOS log" "%~dp0log.bat"
set "AOFOS_PAUSE=onerror"
call "%~dp0_uv.bat" main.py
