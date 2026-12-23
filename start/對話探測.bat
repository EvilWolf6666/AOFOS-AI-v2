@echo off
rem Scripted chat probe against the inference backend (tools/chat_probe.py). Uses a COPY of data/memory.db.
rem Close AOFOS first; keep the inference backend running.
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=always"
call "%~dp0_uv.bat" -m tools.chat_probe
