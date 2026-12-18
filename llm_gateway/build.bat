@echo off
:: ============================================================
:: LLM Gateway - Build Script (PyInstaller onedir)
:: Run from project root: D:\0.litellm\llm_gateway
:: ============================================================
setlocal enabledelayedexpansion

set PYTHON=C:\Users\chenl\.conda\envs\litellm\python.exe
set APPDIR=%~dp0

echo ============================================================
echo  LLM Gateway - Build EXE (PyInstaller onedir)
echo  Source: %APPDIR%
echo ============================================================
echo.

:: Clean previous build
if exist "%APPDIR%build" rmdir /s /q "%APPDIR%build"
if exist "%APPDIR%dist" rmdir /s /q "%APPDIR%dist"

:: Build
echo [1/2] Building EXE...
%PYTHON% -m PyInstaller --noconfirm --clean "%APPDIR%build_gateway.spec"
if !errorlevel! neq 0 (
    echo [ERROR] PyInstaller build failed!
    exit /b 1
)

echo [2/2] Build complete!
echo.
echo ============================================================
echo  Output: %APPDIR%dist\llm-gateway\llm-gateway.exe
echo ============================================================
echo.
echo  Directory contents:
dir "%APPDIR%dist\llm-gateway" /b | findstr /i ".exe"
echo  lib\ directory: %APPDIR%dist\llm-gateway\_internal\ (or similar)
echo.
echo  File size:
for %%f in ("%APPDIR%dist\llm-gateway\llm-gateway.exe") do echo  llm-gateway.exe: %%~zf bytes
echo.
echo  To package as ZIP:
echo    cd %APPDIR%dist
echo    powershell Compress-Archive -Path llm-gateway -DestinationPath ..\llm-gateway-windows.zip
echo.

pause
