@echo off
rem Make blind-review sheets for one eval batch (evaluation/blind_eval.py make).
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=always"
call "%~dp0_uv.bat" evaluation\blind_eval.py make
