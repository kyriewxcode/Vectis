@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "VECTIS_HD_MANIFEST="
if not defined VECTIS_CITY_DXIL_CACHE set "VECTIS_CITY_DXIL_CACHE=%CD%\out\vice_preview\vectis_lod\dxil"
if not defined VECTIS_VT_MIB set "VECTIS_VT_MIB=256"
set "VECTIS_VT_INDEX=%CD%\out\vice_preview\city\textures.json"
set "VECTIS_PACKED_DETAIL_UV="
set "VECTIS_PACKED_EXCLUDE="
set "VECTIS_MATERIAL_AUDIT=%CD%\out\vice_preview\material-audit\audit.json"
if not "%VECTIS_CORE_DETAIL%"=="0" set "VECTIS_PACKED_DETAIL_UV=%CD%\examples\vice_city\core_detail_uv.json"
if not "%VECTIS_CORE_CLEAN%"=="0" set "VECTIS_PACKED_EXCLUDE=%CD%\examples\vice_city\core_exclude.json"
set "PACK=out\vice_preview\city\road"
if not exist "%PACK%\geometry.json" goto missing
if exist target\release\examples\core_city.exe goto run
cargo build --locked --release -p vectis-cli --example core_city
if errorlevel 1 goto failed
:run
target\release\examples\core_city.exe "%PACK%" %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
:missing
echo Missing local Vice City packed scene at %PACK%. 1>&2
:failed
popd
exit /b 1
