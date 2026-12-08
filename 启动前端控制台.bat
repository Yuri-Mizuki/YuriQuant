@echo off
setlocal
cd /d "%~dp0"

set "YQ_PY=python"
if exist ".env" (
  for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    if /i "%%A"=="YQ_PYTHON" set "YQ_PY=%%B"
  )
)

if not exist "web\dist\index.html" (
  echo [1/2] First run: building frontend console...
  pushd web
  if not exist "node_modules" (
    call npm install
    if errorlevel 1 ( popd & goto :fail )
  )
  call npm run build
  if errorlevel 1 ( popd & goto :fail )
  popd
)

echo [2/2] Starting YuriQuant console (with on-demand factor details)...
echo        Keep this window open while using it. Ctrl+C to stop.
echo.
"%YQ_PY%" -m scripts.reporting.serve --open
if errorlevel 1 goto :fail
goto :end

:fail
echo.
echo Launch failed. Check YQ_PYTHON in .env or Node.js installation.
pause
:end
