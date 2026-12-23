@echo off
rem Run the question set (default: v3) against the model in config.LLAMA_SERVER (tools/eval_runner.py).
rem --no-cache: every request sends cache_prompt=false, so each question starts from the same backend state
rem (default for ring tests since 2026-12-19; the cached run left half of the 20 first replies order-dependent).
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=always"
call "%~dp0_uv.bat" -m tools.eval_runner run --no-cache
