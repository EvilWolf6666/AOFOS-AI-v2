@echo off
rem Merge returned blind-review scores for one eval batch (evaluation/blind_eval.py merge).
rem (ASCII only: cmd reads this file in the system code page before chcp runs)
set "AOFOS_PAUSE=always"
call "%~dp0_uv.bat" evaluation\blind_eval.py merge
