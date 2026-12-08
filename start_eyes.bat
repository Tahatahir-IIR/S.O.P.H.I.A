@echo off
title Sophia Eye Tracker
cd /d "%~dp0"
rem Shows a pointer on screen where you are looking; it snaps onto the button/link you look at.
rem First run (about 80 s): follow the 13 dots with your eyes, then keep your eyes on a dot while moving your head as
rem the screen asks (the dot visits 5 places), then 9 check dots, the last 4 with your head turned.
rem The camera can be above, below or beside the screen: where it is gets worked out during the calibration.
rem Your normal mouse clicks keep it calibrated. F7 = fix (look at the cursor, press F7), F8 = mouse control, F9 = pointer on/off.
rem Add --calibrate to redo the calibration, --points 4 for 16 dots, --no-snap for a free pointer only.
py -3.10 -m tools.eye_tracker %*
pause
