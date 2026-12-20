@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
set "VECTIS=target\release\vectis.exe"
set "WORLD=examples\bistro_lookdev\world.vworld"
set "BUILD=out\v04-verification\final-rtx5080\m22\views\bistro_street_corner\build"
if not exist "%BUILD%\latest_revision.json" set "BUILD=out\v04-bistro-view-cache"
set "HDRI=artifacts\bistro\source\Bistro_v5_2\san_giuseppe_bridge_4k.hdr"
set "CHECK="
if /I "%~1"=="--smoke" set "CHECK=--hidden --smoke-frames 10"

if not exist "%VECTIS%" (
    cargo build --locked --release -p vectis-cli
    if errorlevel 1 goto failed
)

"%VECTIS%" --no-debug-layer city view --world "%WORLD%" --build-dir "%BUILD%" ^
    --width 1600 --height 900 ^
    --eye -16.45,1.95,-4.45 --target -1.2,2.55,-0.35 --fov 50.0 --sun 222.0,58.0 ^
    --move-scale 0.22 --gpu-budget 4294967296 --cpu-budget 4294967296 ^
    --physical-sky --shadows --fxaa --hdri "%HDRI%" %CHECK%
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Vectis V0.4 Bistro viewport could not start. Check the messages above.
if not defined CHECK pause
popd
exit /b 1
