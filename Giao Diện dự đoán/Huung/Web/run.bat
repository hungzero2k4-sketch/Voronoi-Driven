@echo off
rem Start the Voronoi buckling viewer on Windows 10/11 (cmd or double-click).
rem   run.bat                       http://127.0.0.1:8765
rem   set PORT=9000 ^& run.bat      other port
rem The first run installs everything via setup.bat.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if "%HOST%"=="" set "HOST=127.0.0.1"
if "%PORT%"=="" set "PORT=8765"

if not exist "backend\.venv\Scripts\python.exe" goto :setup
if not exist "frontend\dist\index.html" goto :setup
goto :start

:setup
echo Environment not found - running setup.bat first
call "%~dp0setup.bat" || (pause & exit /b 1)

:start
set "URL=http://%HOST%:%PORT%"
if "%HOST%"=="0.0.0.0" set "URL=http://127.0.0.1:%PORT%"
echo Starting server: %URL%  (Ctrl+C to stop; models take ~10-30 s to load)
rem Open the browser as soon as the server answers.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 180; $i++) { try { Invoke-WebRequest -UseBasicParsing '%URL%/api/status' | Out-Null; Start-Process '%URL%'; break } catch { Start-Sleep -Seconds 1 } }"
cd backend
".venv\Scripts\python.exe" -m uvicorn app:app --host %HOST% --port %PORT%
if errorlevel 1 pause
