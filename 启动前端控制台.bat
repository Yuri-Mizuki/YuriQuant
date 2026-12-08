@echo off
setlocal
cd /d "%~dp0web"

if not exist "node_modules" (
  echo [1/2] First run: installing web dependencies...
  call npm install
  if errorlevel 1 goto :fail
)

echo [2/2] Starting console. Browser will open automatically.
echo        Keep this window open while using it. Ctrl+C to stop.
echo.
call npm run dev -- --open
goto :end

:fail
echo.
echo Dependency install failed. Check that Node.js is installed: node -v
pause
:end
