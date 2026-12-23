@echo off
rem Run the probe questions against the model in config.LLAMA_SERVER (tools/eval_runner.py probe).
rem Results are judged automatically; see the probe report written into the result folder.
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=always"
echo 1 = all 160 questions (estimated 2 h 40 min)
echo 2 = PA and PD only, 80 questions (estimated 1 h)
choice /c 12 /n /m "Choose 1 or 2: "
if errorlevel 2 (
  call "%~dp0_uv.bat" -m tools.eval_runner probe --no-cache --only PA,PD
) else (
  call "%~dp0_uv.bat" -m tools.eval_runner probe --no-cache
)
