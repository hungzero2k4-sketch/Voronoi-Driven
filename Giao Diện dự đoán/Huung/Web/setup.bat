@echo off
rem One-time setup on Windows 10/11 (cmd or double-click):
rem Python virtual environment + packages (+ frontend build only if dist is missing).
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1

rem --- 1. Python 3.10 - 3.13 (torch 2.6 and scikit-learn 1.7.2 wheels) ----------
set "PY="
for %%v in (3.12 3.11 3.10 3.13) do (
  if not defined PY (
    py -%%v -c "import sys" >nul 2>&1 && set "PY=py -%%v"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo [ERROR] Python 3.10-3.13 not found. Install Python 3.12 from https://www.python.org/downloads/
  echo         and tick "Add python.exe to PATH" during installation.
  goto :fail
)
for /f "delims=" %%i in ('!PY! --version 2^>^&1') do echo [1/3] Python: %%i

rem --- 2. Virtual environment + packages -----------------------------------------
if not exist "backend\.venv\Scripts\python.exe" (
  rem A .venv copied from Linux is unusable on Windows: recreate it in place.
  !PY! -m venv --clear backend\.venv || goto :fail
)
set "VPY=backend\.venv\Scripts\python.exe"
echo [2/3] Installing Python packages (torch CPU, scikit-learn 1.7.2, FastAPI, ...)
"%VPY%" -m pip install --upgrade pip >nul || goto :fail
"%VPY%" -m pip install -r backend\requirements.txt || goto :fail
"%VPY%" -c "import torch, sklearn, fastapi, uvicorn, scipy, pandas, matplotlib, joblib; assert sklearn.__version__ == '1.7.2', sklearn.__version__; print('      torch', torch.__version__, '| scikit-learn', sklearn.__version__)" || goto :fail

rem --- 3. Frontend (prebuilt in frontend\dist; Node.js only needed to rebuild) ---
if exist "frontend\dist\index.html" if /i not "%~1"=="--rebuild-web" (
  echo [3/3] Frontend: using prebuilt frontend\dist
  goto :done
)
where npm >nul 2>&1 || (
  echo [ERROR] frontend\dist is missing and Node.js ^(npm^) is not installed: https://nodejs.org
  goto :fail
)
echo [3/3] Building the frontend
pushd frontend
call npm install || (popd & goto :fail)
call npm run build || (popd & goto :fail)
popd

:done
echo Setup complete. Start the app with run.bat
exit /b 0

:fail
echo Setup failed.
exit /b 1
