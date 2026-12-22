@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing project .venv
    exit /b 1
)
".venv\Scripts\python.exe" "DemoTemplate\BasicDemo.py" --camera 0 %*
exit /b %errorlevel%
