# Restart LiteLLMGateway with fixed start.py
# Run in Admin PowerShell

$ErrorActionPreference = "Stop"
$ServiceName = "LiteLLMGateway"
$NssmDir = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\NSSM.NSSM_Microsoft.Winget.Source_8wekyb3d8bbwe\nssm-2.24-101-g897c7ad\win64"
$env:PATH = "$NssmDir;$env:PATH"

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "[ERROR] Admin required!" -ForegroundColor Red
    Read-Host "Enter to exit"
    exit 1
}

# Stop service
Write-Host "[INFO] Stopping service..."
nssm.exe stop $ServiceName 2>$null
Start-Sleep -Seconds 3

# Kill any leftover python on port 4000
$leftover = netstat -ano | findstr ":4000.*LISTENING" | ForEach-Object { ($_ -split '\s+')[-1] } | Sort-Object -Unique
if ($leftover) {
    foreach ($pid in $leftover) {
        Write-Host "[WARN] Killing leftover PID $pid on port 4000" -ForegroundColor Yellow
        taskkill /F /PID $pid 2>$null
    }
    Start-Sleep -Seconds 2
}

# Start service
Write-Host "[INFO] Starting service..."
nssm.exe start $ServiceName
Start-Sleep -Seconds 5

$svc = Get-Service -Name $ServiceName
Write-Host ""
Write-Host "Status: $($svc.Status)" -ForegroundColor $(if($svc.Status -eq 'Running'){'Green'}else{'Yellow'})

Start-Sleep -Seconds 2
Write-Host ""
Write-Host "=== Log ===" -ForegroundColor Cyan
Get-Content "D:\0.litellm\llm_gateway\logs\service.log" -Tail 10 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }

Write-Host ""
$port = netstat -ano | findstr ":4000.*LISTENING"
if ($port) { Write-Host "[OK] Port 4000 LISTENING" -ForegroundColor Green } else { Write-Host "[FAIL] Port 4000 not listening" -ForegroundColor Red }

Write-Host ""
Write-Host "Now test: stop from services.msc, then start again." -ForegroundColor Cyan
Read-Host "Enter to exit"
