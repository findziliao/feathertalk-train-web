@echo off
setlocal
set "studio=%~dp0"
set "studio_python=%studio%runtime\python.exe"
set "studio_app=%studio%feathertalk-guide\studio_server.py"
if exist "%studio_app%" goto run
set "studio_python=%studio%..\guide6-work\runtime\cpu\Scripts\python.exe"
set "studio_app=%studio%studio_server.py"
if exist "%studio%.venv\Scripts\python.exe" set "studio_python=%studio%.venv\Scripts\python.exe"
if not exist "%studio_python%" (
  echo See README.md to set up the Python environment.
  pause
  exit /b 1
)
:run
"%studio_python%" -Es "%studio_app%" --open %*
if errorlevel 1 pause
