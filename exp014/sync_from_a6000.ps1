# Incremental Read-Only Status & Evidence Sync from A6000 (`C:\opengen_exp014`)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$evDir = Join-Path $PSScriptRoot "evidence"
$repDir = Join-Path $PSScriptRoot "reports"
New-Item -ItemType Directory -Force -Path $evDir | Out-Null
New-Item -ItemType Directory -Force -Path $repDir | Out-Null

Write-Host "=== [1/3] Live A6000 Daemon Heartbeat & Queue Status ===" -ForegroundColor Cyan
ssh -o BatchMode=yes a6000 "type C:\opengen_exp014\heartbeat\daemon_heartbeat.json & nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv"
ssh -o BatchMode=yes a6000 'powershell -NoProfile -Command "Get-ChildItem C:\opengen_exp014\queue\*.json | ForEach-Object { $j = Get-Content $_.FullName | ConvertFrom-Json; Write-Output (\"{0,-34} status={1,-12} attempts={2} wall_min={3}\" -f $j.job_id, $j.status, $j.attempts, $j.wall_min) }"'

Write-Host "`n=== [2/3] Pulling Latest Evidence & Morning Digest ===" -ForegroundColor Cyan
scp "a6000:C:/opengen_exp014/evidence/*.json*" $evDir
scp "a6000:C:/opengen_exp014/heartbeat/daemon_heartbeat.json" (Join-Path $evDir "latest_daemon_heartbeat.json")
ssh -o BatchMode=yes a6000 "if exist C:\opengen_exp014\reports\MORNING_DIGEST_EXP014.md echo HAS_DIGEST" | ForEach-Object {
    if ($_ -match "HAS_DIGEST") {
        scp "a6000:C:/opengen_exp014/reports/MORNING_DIGEST_EXP014.md" $repDir
    }
}

Write-Host "`n=== [3/3] Tail of A6000 Daemon Log ===" -ForegroundColor Cyan
ssh -o BatchMode=yes a6000 'powershell -NoProfile -Command "Get-Content C:\opengen_exp014\logs\daemon_stdout.log -Tail 20"'
