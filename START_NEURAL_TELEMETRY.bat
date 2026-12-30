@echo off
setlocal

REM One-click frameless second-monitor launcher for neural-telemetry
set "PORT=8787"
set "URL=http://127.0.0.1:%PORT%"

REM Prefer a Windows install; otherwise use the one in the default WSL distribution
where neural-telemetry >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    start "neural-telemetry" /MIN cmd /c "neural-telemetry --demo --port %PORT%"
) else (
    start "neural-telemetry" /MIN wsl -- bash -lc "neural-telemetry --demo --port %PORT%"
)

REM Wait briefly for localhost server to start
timeout /t 2 /nobreak >nul

REM Launch frameless Edge or Chrome window (falls back to default browser)
set "EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
set "EDGE64=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
set "CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe"

if exist "%EDGE%" (
    start "" "%EDGE%" --app=%URL% --window-size=1600,900
) else if exist "%EDGE64%" (
    start "" "%EDGE64%" --app=%URL% --window-size=1600,900
) else if exist "%CHROME%" (
    start "" "%CHROME%" --app=%URL% --window-size=1600,900
) else (
    start "" "%URL%"
)

endlocal
