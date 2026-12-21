@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
set "PYTHONIOENCODING=utf-8"
if exist "out\ue_city\deps\numpy" set "PYTHONPATH=%CD%\out\ue_city\deps;%PYTHONPATH%"
set "PROFILE=--profile examples\vice_city\core_detail_uv.json"
if "%VECTIS_CORE_DETAIL%"=="0" set "PROFILE="
set "EXCLUDE=--exclude examples\vice_city\core_exclude.json"
if "%VECTIS_CORE_CLEAN%"=="0" set "EXCLUDE="
python -B tools\packed_city\audit_materials.py out\vice_preview\city\road out\vice_preview\material-audit --index out\vice_preview\city\textures.json %PROFILE% %EXCLUDE%
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
