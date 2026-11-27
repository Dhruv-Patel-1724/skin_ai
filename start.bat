@echo off
REM ===== Double-click this: it sets up automatically the first time, then starts the app =====
cd /d "%~dp0"
if exist venv\Scripts\activate.bat goto go
call setup.bat
:go
call run.bat
