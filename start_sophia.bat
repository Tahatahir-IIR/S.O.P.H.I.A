@echo off
title S.O.P.H.I.A
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
rem Voice mode. Add --text to type instead of speaking, --mute to silence her, --no-avatar to skip the 3D buddy.
py -3.10 main.py %*
pause
