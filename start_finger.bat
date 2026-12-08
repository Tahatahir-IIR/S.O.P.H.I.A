@echo off
title Sophia Finger Tracker
cd /d "%~dp0"
rem A pointer on screen that follows your index fingertip (webcam). No calibration, no eye tracking.
rem Point with your index finger (other fingers curled): the pointer appears at the mouse cursor and follows your fingertip.
rem Relax your hand: it stays where it is (move your hand back, point again, carry on).
rem F8 = mouse control (the real cursor follows; stick your thumb out and tap it down to click), F9 = pointer on/off.
rem Add --mouse to start with mouse control on, --gain 2.5 for a faster pointer, --no-snap for a free pointer only.
rem Only one program can use the webcam: close the eye tracker (start_eyes.bat) first.
py -3.10 -m tools.finger_tracker %*
pause
