@echo off
setlocal
title NeuralWRF installer
cd /d "%~dp0"
if not exist "installer\install.py" (
  echo Unpack the whole ZIP file first: right-click it and choose Extract All.
  goto end
)
call :find
if defined PY goto run
echo NeuralWRF needs Python 3.13, and it is not on this computer.
where winget >nul 2>nul
if errorlevel 1 goto manual
choice /m "Install Python 3.13 now, from the official source"
if errorlevel 2 goto manual
winget install -e --id Python.Python.3.13 --scope user --accept-source-agreements --accept-package-agreements
call :find
if defined PY goto run
:manual
echo Install Python 3.13 from https://www.python.org/downloads/ and run this file again.
goto end
:run
%PY% "installer\install.py" %*
:end
echo.
pause
exit /b

:find
set "PY="
for %%v in (3.13 3.12 3.11 3.14 3.10) do if not defined PY ( py -%%v -c "import venv" >nul 2>nul && set "PY=py -%%v" )
if defined PY exit /b
for %%v in (313 312 311 314 310) do if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python%%v\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python%%v\python.exe"
if defined PY exit /b
python -c "import sys,venv; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,14))" >nul 2>nul && set "PY=python"
exit /b
