@echo off
rem Registers the nightly womb cycle in Windows Task Scheduler (03:30, only when the PC is idle, AC power).
rem Run once. To remove:  schtasks /delete /tn "Sophia Womb" /f
set ROOT=%~dp0..
schtasks /create /f /tn "Sophia Womb" /sc daily /st 03:30 /tr "cmd /c cd /d \"%ROOT%\" && py -3.10 training\womb.py >> training\womb_task.log 2>&1" /rl limited
echo Task "Sophia Womb" created: nightly at 03:30. Check training\womb.log after the first night.
pause
