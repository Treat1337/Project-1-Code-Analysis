@echo off
chcp 65001 >nul
setlocal EnableExtensions

cd /d "%~dp0"

echo ==============================================================================
echo   CODE_ANALYSIS - AUTOMATED INSTALLER (WINDOWS)
echo ==============================================================================

set "PY_CMD="

where python >nul 2>&1
if %ERRORLEVEL%==0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if %ERRORLEVEL%==0 (
        set "PY_CMD=py -3"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Khong tim thay Python tren may.
    echo         Vui long cai dat Python 3.10+ tai https://www.python.org/downloads/
    echo         Luu y tick chon "Add python.exe to PATH".
    echo.
    pause
    exit /b 1
)

echo [INFO] Dang chay install.py bang: %PY_CMD%
echo.

%PY_CMD% "%~dp0install.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if %EXIT_CODE%==0 (
    echo [DONE] Hoan tat qua trinh cai dat / kiem tra.
) else if %EXIT_CODE%==130 (
    echo [CANCELLED] Nguoi dung da huy cai dat.
) else (
    echo [WARN] Qua trinh ket thuc voi ma loi: %EXIT_CODE%. Xem bang tong ket o tren.
)

pause
exit /b %EXIT_CODE%
