@echo off
rem Repeat probe for TODO C1 item 1 (tools/repeat_probe.py): two similar lines in a row, frequency_penalty 0.0 vs 0.4.
rem Uses throwaway empty memory DBs; the real data/memory.db is not touched.
rem Close AOFOS first; keep the inference backend running. About 10 minutes.
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=always"
call "%~dp0_uv.bat" -m tools.repeat_probe
