@echo off
REM ===== Start the app (after setup) =====
cd /d "%~dp0"
if exist venv\Scripts\activate.bat goto havevenv
echo Please run setup.bat first.
pause
exit /b 1

:havevenv
call venv\Scripts\activate.bat

REM Admin password is stored in admin_password.txt (created on first start). Keep it private.
if exist admin_password.txt goto havepw
set /p NEWPW=Choose an admin password (letters and numbers only): 
>admin_password.txt echo %NEWPW%
:havepw
set /p ADMIN_PASSWORD=<admin_password.txt

REM Set to 1 only if you really need to keep customer photos (needs consent + security)
set SAVE_IMAGES=0

echo.
echo Starting... the browser opens by itself. If not, open http://localhost:8501
python -m streamlit run app.py
pause
