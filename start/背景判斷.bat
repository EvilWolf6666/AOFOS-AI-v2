@echo off
rem Background memory judging while AOFOS is closed (the inference backend must stay running).
rem Exits by itself when done, or as soon as AOFOS starts. Window stays open on error.
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=onerror"
call "%~dp0_uv.bat" -m tools.judge_worker
