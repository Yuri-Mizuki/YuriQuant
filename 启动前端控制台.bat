@echo off
setlocal
cd /d "%~dp0"

set "YQ_PY=python"
if exist ".env" (
  for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    if /i "%%A"=="YQ_PYTHON" set "YQ_PY=%%B"
  )
)

set "YQ_PYW=%YQ_PY:python.exe=pythonw.exe%"
if not exist "%YQ_PYW%" set "YQ_PYW=%YQ_PY%"

rem Rebuild when dist is missing, or when web\src is newer than dist
set "NEED_BUILD=0"
if not exist "web\dist\index.html" set "NEED_BUILD=1"
if "%NEED_BUILD%"=="0" (
  powershell -NoProfile -Command "$d=(Get-Item 'web\dist\index.html').LastWriteTime; $n=(Get-ChildItem 'web\src' -Recurse -File | Measure-Object LastWriteTime -Maximum).Maximum; if ($n -gt $d) { exit 1 } else { exit 0 }"
  if errorlevel 1 set "NEED_BUILD=1"
)

if "%NEED_BUILD%"=="1" (
  echo [1/2] Building frontend console...
  pushd web
  if not exist "node_modules" (
    call npm install
    if errorlevel 1 ( popd & goto :fail )
  )
  call npm run build
  if errorlevel 1 ( popd & goto :fail )
  popd
)

rem Launch windowless in background; if port 8765 is already running, serve.py opens browser and exits cleanly
start "" "%YQ_PYW%" -m scripts.reporting.serve --open
goto :end

:fail
echo.
echo Launch failed. Check YQ_PYTHON in .env, Node.js installation, or the error above.
pause
:end
