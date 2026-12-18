@echo off
title Stop LLM Gateway
echo [1/2] Stopping LiteLLMGateway service...
call nssm.exe stop LiteLLMGateway
if %errorlevel% neq 0 (
    echo [WARN] nssm stop failed, trying taskkill...
    goto force_kill
)
echo [OK] Stop command sent.
echo [2/2] Waiting for process cleanup...
set /a i=0
:wait_clean
timeout /t 1 /nobreak >nul
tasklist /fi "imagename eq python.exe" 2>nul | findstr /i "python.exe" >nul 2>&1
if not %errorlevel%==0 goto done
set /a i+=1
if %i% geq 10 (
    echo [WARN] Python still running after 10s, force killing...
    goto force_kill
)
goto wait_clean

:force_kill
echo Force killing all Python processes on port 4000...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr :4000 ^| findstr LISTENING') do (
    if defined pid (
        taskkill /F /PID !pid! >nul 2>&1
    ) else (
        set pid=%%p
        taskkill /F /PID %%p >nul 2>&1
    )
)
timeout /t 1 /nobreak >nul
netstat -ano | findstr /r /c:":4000.*LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [WARN] Port 4000 still in use. Check manually.
    netstat -ano | findstr /r /c:":4000.*LISTENING"
) else (
    echo [OK] Port 4000 released.
)

:done
echo [OK] Service stopped.
echo.
tasklist /fi "imagename eq python.exe" 2>nul | findstr /i "python.exe" >nul 2>&1
if not %errorlevel%==0 (
    echo [OK] No python processes remaining.
) else (
    echo [WARN] Python processes still exist:
    tasklist /fi "imagename eq python.exe" /fo list /nh 2>nul | findstr "PID"
)
