@echo off
rem Shared part of every start\*.bat that runs Python: UTF-8 console, project root, uv check,
rem then "uv run --locked python <args>". Not meant to be double-clicked.
rem Usage (from another bat in this folder):
rem   set "AOFOS_PAUSE=always"     always | onerror | never   (unset = always)
rem   call "%~dp0_uv.bat" -m tools.chat_probe --baseline
rem Runs in the uv environment (.venv) defined by pyproject.toml + uv.lock. No fallback to system Python:
rem missing uv or an out-of-date uv.lock stops here with an error.
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0.."
if "%AOFOS_PAUSE%"=="" set "AOFOS_PAUSE=always"
where uv >nul 2>nul
if errorlevel 1 (
  echo [ERROR] uv not found in PATH. Install uv, reopen this window, then retry.
  pause
  exit /b 1
)
uv run --locked python %*
set "RC=%errorlevel%"
if /i "%AOFOS_PAUSE%"=="always" pause
if /i "%AOFOS_PAUSE%"=="onerror" if not "%RC%"=="0" pause
endlocal & exit /b %RC%
