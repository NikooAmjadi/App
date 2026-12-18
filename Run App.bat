@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "app_python=python"
if exist ".venv\Scripts\python.exe" set "app_python=.venv\Scripts\python.exe"
"%app_python%" "app.py" %*
set "app_exit=%errorlevel%"
popd
if not "%app_exit%"=="0" pause
exit /b %app_exit%
