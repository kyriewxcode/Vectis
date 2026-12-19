@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
set "VECTIS=target\release\vectis.exe"
set "DEMO=out\v02-demo"
set "CHECK="
if /I "%~1"=="--smoke" set "CHECK=--hidden --smoke-frames 60"

cargo build --locked --release --workspace --bins
if errorlevel 1 goto failed
if exist "%DEMO%\arcade\world.vworld" goto view
"%VECTIS%" city generate --out "%DEMO%\arcade" --instances 10000 --arcade
if errorlevel 1 goto failed

:view
"%VECTIS%" --no-debug-layer city view --world "%DEMO%\arcade\world.vworld" --build-dir "%DEMO%\cache" ^
    --width 1600 --height 900 --virtual-geometry --dxr --physical-sky --shadows --hi-z ^
    --clouds --cloud-coverage 0.3 --cloud-target 0.72 --cloud-ticks 900 --weather-seed 42 %CHECK%
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Vectis could not start. Check the messages above.
if not defined CHECK pause
popd
exit /b 1
