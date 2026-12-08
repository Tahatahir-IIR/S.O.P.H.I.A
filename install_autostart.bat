@echo off
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Startup')+'\Sophia.lnk'); $s.TargetPath='%~dp0start_sophia.bat'; $s.WorkingDirectory='%~dp0'; $s.WindowStyle=7; $s.Save()"
echo Sophia will start with Windows. Delete %%APPDATA%%\Microsoft\Windows\Start Menu\Programs\Startup\Sophia.lnk to undo.
pause
