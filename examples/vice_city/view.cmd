@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "VICE=out\vice_preview"
set "VECTIS_STARTUP_LOG=1"
if not defined VECTIS_CITY_CACHE set "VECTIS_CITY_CACHE=%CD%\%VICE%\vectis_lod\startup"
if not defined VECTIS_CITY_DXIL_CACHE set "VECTIS_CITY_DXIL_CACHE=%CD%\%VICE%\vectis_lod\dxil"
if not defined VECTIS_VT_MIB set "VECTIS_VT_MIB=256"
set "VECTIS_HD_MANIFEST=%CD%\%VICE%\plaza_hd\hd_map.txt"
set "VECTIS_HD_ROOT=%CD%\%VICE%\hd_bc"
if not exist "%VICE%\plaza_hd\core.vworld" goto missing
if not exist "%VECTIS_HD_MANIFEST%" goto missing
if not exist "%VECTIS_HD_ROOT%\" goto missing
if exist target\release\vectis.exe goto run
cargo build --locked --release -p vectis-cli --bin vectis
if errorlevel 1 goto failed
:run
set "CACHE_MODE="
if exist "%VICE%\vectis_lod\plaza\latest_revision.json" set "CACHE_MODE=--use-baked"
target\release\vectis.exe --no-debug-layer city view ^
 --world "%VICE%\plaza_hd\core.vworld" --build-dir "%VICE%\vectis_lod\plaza" %CACHE_MODE% ^
 --width 1920 --height 1080 --eye=-121.80862975,4.65182136,-308.56658468 --target=-122.77862975,4.72582136,-308.33558468 ^
 --fov 59 --move-scale 0.17 --sun 123,51 --exposure 0.92 --physical-sky --shadows --fxaa ^
 --cpu-budget 6442450944 --gpu-budget 7516192768 --mesh-budget 2147483648 ^
 --stream-timeout-secs 240 --virtual-geometry --hi-z --cluster-lod %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
:missing
echo Missing local Vice City plaza_hd world, HD texture list or hd_bc directory in %VICE%. 1>&2
:failed
popd
exit /b 1
