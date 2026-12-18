# LLM Gateway - Windows Service Install (PyInstaller EXE)
# Run in Admin PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\install-service.ps1

$ErrorActionPreference = "Stop"

# ---- Edit these for your machine ----
$ExePath   = ".\llm-gateway.exe"
$ServiceName = "LiteLLMGateway"
$AdminUrl  = "http://localhost:4000/admin"

# ---- Admin check ----
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "[ERROR] Admin privilege required. Open PowerShell as Administrator and rerun." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# ---- Resolve paths ----
$scriptDir = $PSScriptRoot
$exeAbs = Join-Path $scriptDir $ExePath
$appDir = $scriptDir
$logDir = Join-Path $scriptDir "logs"

if (-not (Test-Path $exeAbs)) {
    Write-Host "[ERROR] EXE not found: $exeAbs" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}

# ---- Stop/remove existing service ----
$existing = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "[WARN] Existing service found, removing..." -ForegroundColor Yellow
    if ($existing.Status -eq 'Running') {
        nssm.exe stop $ServiceName 2>$null
        Start-Sleep -Seconds 2
    }
    nssm.exe remove $ServiceName confirm
    Start-Sleep -Seconds 1
}

# ---- Install service ----
Write-Host "[INFO] Installing service $ServiceName ..." -ForegroundColor Cyan

# AppDirectory is where the EXE runs; NSSM passes it as working dir
nssm.exe install $ServiceName $exeAbs
nssm.exe set $ServiceName AppDirectory $appDir
nssm.exe set $ServiceName Start SERVICE_AUTO_START
nssm.exe set $ServiceName Description "LiteLLM LLM Gateway - proxy on port 4000"
nssm.exe set $ServiceName AppRestartDelay 5000
nssm.exe set $ServiceName AppThrottle 5000

# Logs (append)
nssm.exe set $ServiceName AppStdout "$logDir\service.log"
nssm.exe set $ServiceName AppStderr "$logDir\service.log"
nssm.exe set $ServiceName AppStdoutCreationDisposition 4
nssm.exe set $ServiceName AppStderrCreationDisposition 4

# Rotate logs (10MB, keep 3)
nssm.exe set $ServiceName AppRotateFiles 1
nssm.exe set $ServiceName AppRotateOnline 1
nssm.exe set $ServiceName AppRotateBytes 10485760

# Stop methods (EXE should handle SIGBREAK)
nssm.exe set $ServiceName AppStopMethodSkip 0
nssm.exe set $ServiceName AppStopMethodConsole 5000
nssm.exe set $ServiceName AppStopMethodWindow 5000
nssm.exe set $ServiceName AppStopMethodThreads 5000

Write-Host "[OK] Service installed" -ForegroundColor Green

# ---- Start ----
$start = Read-Host "Start service now? (Y/N)"
if ($start -in @('Y','y')) {
    nssm.exe start $ServiceName
    Start-Sleep -Seconds 3
    $svc = Get-Service -Name $ServiceName
    if ($svc.Status -eq 'Running') {
        Write-Host "[OK] Service running. Admin: $AdminUrl" -ForegroundColor Green
    } else {
        Write-Host "[WARN] Service not running. Check: $logDir\service.log" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Commands:" -ForegroundColor Yellow
Write-Host "  Start   : nssm start $ServiceName" -ForegroundColor White
Write-Host "  Stop    : nssm stop $ServiceName" -ForegroundColor White
Write-Host "  Restart : nssm restart $ServiceName" -ForegroundColor White
Write-Host "  Status  : nssm status $ServiceName" -ForegroundColor White
Write-Host "  Uninstall: nssm remove $ServiceName confirm" -ForegroundColor White
Write-Host ""

Read-Host "Press Enter to exit"
