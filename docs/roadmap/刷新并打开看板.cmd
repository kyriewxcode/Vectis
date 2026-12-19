@echo off
setlocal
python "%~dp0sync_board.py"
if errorlevel 1 (
    echo Refresh failed. The existing snapshot will open instead.
    pause
) else if exist "%~dp0showcase.py" (
    python -B "%~dp0showcase.py"
    if errorlevel 1 (
        echo Could not refresh the gallery. Keeping the current gallery.
        pause
    )
)
start "" "%~dp0index.html"
