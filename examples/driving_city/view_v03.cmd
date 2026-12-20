@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
set "VECTIS=target\release\vectis.exe"
set "CACHE=out\v03-drive-cache"
set "CHECK="
if /I "%~1"=="--smoke" set "CHECK=--hidden --smoke-frames 60"
if /I "%~1"=="--replay" set "CHECK=--replay"

cargo build --locked --release -p vectis-cli --bin vectis
if errorlevel 1 goto failed

"%VECTIS%" --no-debug-layer drive ^
    --world "examples\driving_city\world.vworld" ^
    --track "examples\driving_city\tracks\v03_drive_track.json" ^
    --build-dir "%CACHE%" ^
    --width 1600 --height 900 ^
    --physical-sky --shadows --hi-z %CHECK%
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Vectis V0.3 driving viewport could not start. Check the messages above.
if not defined CHECK pause
popd
exit /b 1
