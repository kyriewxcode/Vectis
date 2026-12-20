@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
set "VECTIS=target\release\vectis.exe"
set "MODE=day"
set "CHECK="
set "EXTRA="

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="day" (
    set "MODE=day"
    shift
    goto parse_args
)
if /I "%~1"=="dusk" (
    set "MODE=dusk"
    shift
    goto parse_args
)
if /I "%~1"=="--smoke" (
    set "CHECK=--hidden --smoke-frames 10"
    shift
    goto parse_args
)
set "EXTRA=%EXTRA% %~1"
shift
goto parse_args

:args_done
if /I "%MODE%"=="dusk" (
    set "WORLD=examples\emerald_square\world_dusk.vworld"
    set "BUILD=out\v05-emerald-dusk-view-cache"
    set "HDRI=artifacts\emerald_square\source\EmeraldSquare_v4_1\EmeraldSquare_v4_1\night_sky.hdr"
    set "EYE=-38.4,2.0,62.0"
    set "TARGET=-35.0,4.5,48.0"
    set "FOV=48.0"
    set "SUN=138.48,-6.0"
    set "V05_FLAGS=--soft-shadows --local-shadows"
) else (
    set "WORLD=examples\emerald_square\world_day.vworld"
    set "BUILD=out\v05-emerald-day-view-cache"
    set "HDRI=artifacts\emerald_square\source\EmeraldSquare_v4_1\EmeraldSquare_v4_1\symmetrical_garden_4k.hdr"
    set "EYE=-16.0,2.2,3.0"
    set "TARGET=18.0,10.0,-14.0"
    set "FOV=48.0"
    set "SUN=138.48,48.31"
    set "V05_FLAGS=--soft-shadows"
)

if not exist "%VECTIS%" (
    cargo build --locked --release -p vectis-cli
    if errorlevel 1 goto failed
)

"%VECTIS%" --no-debug-layer city view --world "%WORLD%" --build-dir "%BUILD%" ^
    --width 1600 --height 900 ^
    --eye %EYE% --target %TARGET% --fov %FOV% --sun %SUN% ^
    --move-scale 0.30 --gpu-budget 10737418240 --cpu-budget 4294967296 ^
    --physical-sky --shadows --fxaa --hdri "%HDRI%" %V05_FLAGS% %CHECK% %EXTRA%
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Vectis V0.5 Emerald Square viewport could not start. Check the messages above.
if not defined CHECK pause
popd
exit /b 1
