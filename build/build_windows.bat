@echo off
REM ============================================================================
REM  QibVision - one-click Windows build
REM  Produces:  dist\QibVision\                 (portable application folder)
REM             dist\QibVision_Setup_<ver>.exe  (installer, if Inno Setup 6.3+ is installed)
REM             dist\QibVision_portable_<ver>.zip (fallback when Inno Setup is missing)
REM
REM  Run this from the Python environment that already runs the training scripts
REM  (torch, torchvision, timm, opencv ...). Double-click or:   build\build_windows.bat
REM  Optional: set QIBVISION_REPO=D:\path\to\repo   if the repository is not the parent folder.
REM ============================================================================
setlocal
cd /d "%~dp0\.."
echo.
echo ===== QibVision build =====
echo Project folder: %CD%
echo Python:
python -c "import sys; print(sys.version); print(sys.executable)" || goto :nopython
echo.

echo [1/5] Installing build tools (PyInstaller, Pillow, PySide6) ...
python -m pip install --upgrade pyinstaller pyinstaller-hooks-contrib pillow PySide6 pycocotools matplotlib >nul || goto :err

echo [2/5] Staging the model repository code (model/, utils/, block/, dataloader/) ...
python build\stage_repo.py %QIBVISION_REPO% || goto :err

echo [3/5] Generating the application icon ...
python build\make_icon.py || goto :err

echo [4/5] Building the application with PyInstaller (this can take 5-15 minutes, the folder is several GB) ...
if exist dist\QibVision rmdir /s /q dist\QibVision
python -m PyInstaller build\qibvision.spec --noconfirm --clean --distpath dist --workpath build\_work || goto :err
echo        -> dist\QibVision\QibVision.exe

echo [5/5] Creating the installer with Inno Setup ...
set "ISCC="
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if exist "%LocalAppData%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LocalAppData%\Programs\Inno Setup 6\ISCC.exe"
if defined ISCC (
    "%ISCC%" build\installer.iss || goto :err
    echo        -> dist\QibVision_Setup_*.exe
) else (
    echo        Inno Setup not found - creating a portable zip instead.
    echo        Install Inno Setup 6 from https://jrsoftware.org/isdl.php and run this script again for a Setup.exe.
    python build\zip_portable.py || goto :err
)
echo.
echo ===== Build finished =====
pause
exit /b 0

:nopython
echo ERROR: python was not found on PATH. Open the Anaconda/venv prompt of the training environment first.
pause
exit /b 1

:err
echo.
echo ===== BUILD FAILED (see messages above) =====
pause
exit /b 1
