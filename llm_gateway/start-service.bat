@echo off
title LLM Gateway Service Manager
setlocal enabledelayedexpansion
set "SERVICE=LiteLLMGateway"
set "PORT=4000"
set "ADMIN=admin"
set "PASSWORD=YOUR_ADMIN_PASSWORD"

echo ============================================================
echo  LLM Gateway - Service Manager
echo ============================================================
echo.

:: Check if port is already listening
netstat -ano | findstr /r /c:":%PORT%.*LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [INFO] Port %PORT% is already listening.
    echo [INFO] Service is already running.
    goto done
)

:: Check if service is already started
sc query %SERVICE% 2>nul | findstr "RUNNING" >nul 2>&1
if %errorlevel%==0 (
    echo [INFO] Service %SERVICE% is already running.
    goto done
)

:: Check for existing python/nssm processes
tasklist /fi "imagename eq python.exe" 2>nul | findstr /i "python.exe" >nul 2>&1
if %errorlevel%==0 (
    echo [INFO] Python processes detected. Checking service state...
    goto start
)

tasklist /fi "imagename eq nssm.exe" 2>nul | findstr /i "nssm.exe" >nul 2>&1
if %errorlevel%==0 (
    echo [INFO] NSSM processes detected. Checking service state...
    goto start
)

:start
echo [1/3] Starting service %SERVICE%...
nssm start %SERVICE%
if %errorlevel% neq 0 (
    echo [ERROR] Failed to start service %SERVICE%
    echo [ERROR] Check if NSSM is installed and service exists.
    goto error
)

echo [2/3] Waiting for port %PORT% to become available...
set /a i=0
:wait_loop
timeout /t 1 /nobreak >nul
netstat -ano | findstr /r /c:":%PORT%.*LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [OK] Port %PORT% is listening.
    goto verify
)
set /a i+=1
if %i% geq 30 (
    echo [ERROR] Timeout waiting for port %PORT% to become available.
    echo [ERROR] Check service logs for errors.
    goto error
)
goto wait_loop

:verify
echo [3/3] Verifying service status...
sc query %SERVICE% | findstr "STATE" | findstr "RUNNING" >nul 2>&1
if %errorlevel%==0 (
    echo [OK] Service %SERVICE% is RUNNING.
) else (
    echo [WARN] Service state may not be RUNNING.
    sc query %SERVICE%
)

echo.
echo ============================================================
echo  LLM Gateway Service Started
echo ============================================================
echo.
echo  Service Name: %SERVICE%
echo  Port:         %PORT%
echo  Proxy API:    http://localhost:%PORT%/v1/chat/completions
echo  Models:       http://localhost:%PORT%/v1/models
echo  Admin Panel:  http://localhost:%PORT%/admin
echo  Login:        %ADMIN% / %PASSWORD%
echo.
echo  Log:          D:\0.litellm\llm_gateway\logs\service.log
echo.
goto done

:error
echo.
echo ============================================================
echo  Service Start Failed
echo ============================================================
echo.
echo  Please check:
echo  - NSSM installation: nssm version
echo  - Service exists:    nssm status %SERVICE%
echo  - Port %PORT% usage:  netstat -ano ^| findstr %PORT%
echo  - Logs:              D:\0.litellm\llm_gateway\logs\service.log
echo.
exit /b 1

:done
echo ============================================================
echo.
pause
