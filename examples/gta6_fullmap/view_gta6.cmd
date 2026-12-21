@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "VECTIS_HD_MANIFEST="
set "VECTIS_VT_INDEX="
set "VECTIS_PACKED_DETAIL_UV="
set "VECTIS_PACKED_EXCLUDE="
if not defined VECTIS_CITY_DXIL_CACHE set "VECTIS_CITY_DXIL_CACHE=%CD%\out\gta6_world\dxil"
if not defined VECTIS_VT_MIB set "VECTIS_VT_MIB=512"
if not defined VECTIS_WORLD set "VECTIS_WORLD=out\gta6_world"
if /I "%~1"=="--world" goto check_bin
if not exist "%VECTIS_WORLD%\world.json" goto missing
:check_bin
if exist target\release\examples\open_world.exe goto run
cargo build --locked --release -p vectis-cli --example open_world
if errorlevel 1 goto failed
:run
if /I "%~1"=="--world" (
    target\release\examples\open_world.exe %*
) else (
    target\release\examples\open_world.exe "%VECTIS_WORLD%" %*
)
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
:missing
echo Missing cooked open-world directory at %VECTIS_WORLD% (missing world.json). 1>&2
echo Run cook_world --mode tiles and cook_textures.py first, or pass --world ^<dir^>. 1>&2
:failed
popd
exit /b 1
