@echo off
rem Manual review: yes = approve, no = reject, Enter = skip. Closes when done.
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=onerror"
call "%~dp0_uv.bat" -m tools.memory_review
