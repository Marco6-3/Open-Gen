param(
    [long]$SoftStopEpoch = 1797945305,
    [long]$HardKillEpoch = 1797945480,
    [string]$BaseDir = "C:\opengen_exp009"
)

$ErrorActionPreference = "Continue"
$LogFile = Join-Path $BaseDir "logs\watchdog.log"
$StopFlag = Join-Path $BaseDir "STOP_NOW.flag"
$ExitFlag = Join-Path $BaseDir "WATCHDOG_EXIT.flag"
$VenvPrefix = (Join-Path $BaseDir "venv\").ToLower()

New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null

function Write-WatchLog([string]$Msg) {
    $ts = [DateTimeOffset]::Now.ToString("o")
    $ep = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $line = "[$ts | epoch=$ep] $Msg"
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

Write-WatchLog "WATCHDOG STARTED pid=$PID soft_stop_epoch=$SoftStopEpoch hard_kill_epoch=$HardKillEpoch venv_prefix=$VenvPrefix"
$softIssued = $false

while ($true) {
    $nowEp = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    if (Test-Path $ExitFlag) {
        Write-WatchLog "EXIT FLAG detected; watchdog exiting cleanly."
        break
    }

    $venvProcs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.ToLower().StartsWith($VenvPrefix)
    })
    $procInfo = if ($venvProcs.Count -gt 0) {
        ($venvProcs | ForEach-Object { "pid=$($_.ProcessId)" }) -join ","
    } else {
        "none"
    }
    Write-WatchLog "HEARTBEAT venv_procs=[$procInfo] soft_issued=$softIssued"

    if (-not $softIssued -and $nowEp -ge $SoftStopEpoch) {
        $softIssued = $true
        "SOFT_STOP epoch=$nowEp" | Out-File -FilePath $StopFlag -Encoding UTF8 -Force
        Write-WatchLog "SOFT STOP FLAG written: $StopFlag"
    }

    if ($nowEp -ge $HardKillEpoch) {
        Write-WatchLog "HARD KILL DEADLINE reached! Checking Exp009 venv stragglers..."
        if (-not (Test-Path $StopFlag)) {
            "HARD_STOP epoch=$nowEp" | Out-File -FilePath $StopFlag -Encoding UTF8 -Force
        }
        $stragglers = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
            $_.ExecutablePath -and $_.ExecutablePath.ToLower().StartsWith($VenvPrefix)
        })
        foreach ($p in $stragglers) {
            try {
                Write-WatchLog "TERMINATING straggler pid=$($p.ProcessId) path=$($p.ExecutablePath)"
                Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
            } catch {
                Write-WatchLog "WARN failed to terminate pid=$($p.ProcessId): $($_.Exception.Message)"
            }
        }
        Write-WatchLog "HARD KILL complete (count=$($stragglers.Count)). Watchdog exiting."
        break
    }

    Start-Sleep -Seconds 60
}
