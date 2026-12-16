@echo off
chcp 65001 >nul 2>&1
setlocal
cd /d "%~dp0"
title UTWO UVR Studio - ออกเวอร์ชันใหม่ (Auto Release)

echo ==================================================================
echo   UTWO UVR Studio - ออกเวอร์ชันใหม่อัตโนมัติ (GitHub Release)
echo ==================================================================
echo.
set "NOTES="
set /p "NOTES=รายละเอียดอัปเดต (กด Enter เพื่อข้ามและสร้างให้อัตโนมัติ): "
echo.

if defined NOTES (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0release.ps1" -Bump patch -CommitAll -Notes "%NOTES%"
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0release.ps1" -Bump patch -CommitAll
)

echo.
if %ERRORLEVEL% EQU 0 (
    echo [OK] ออกเวอร์ชันใหม่เรียบร้อยแล้ว! แอปทุกเครื่องจะดาวน์โหลดอัปเดตเองอัตโนมัติ
) else (
    echo [ERROR] เกิดข้อผิดพลาดระหว่างออกเวอร์ชัน กรุณาดูข้อความด้านบน
)
echo.
pause
