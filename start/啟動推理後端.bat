@echo off
rem Start llama-server with config.LLAMA_SERVER (tools/start_llama_server.py).
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=always"
call "%~dp0_uv.bat" -m tools.start_llama_server
