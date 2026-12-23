@echo off
rem No-cache baseline (tools/cache_probe.py --repeat-full): full question set twice with cache_prompt=false,
rem then compares every reply. Run 1 is the new baseline. About 26 minutes.
rem Close AOFOS first; keep the inference backend running. Does not change config.py or restart the backend.
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=always"
call "%~dp0_uv.bat" -m tools.cache_probe --repeat-full
