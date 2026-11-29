param(
    [Parameter(Mandatory = $true)]
    [int]$LegacyPid,

    [ValidateRange(2, 25)]
    [int]$Seeds = 25
)

$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$experiment = (Resolve-Path (Join-Path $workspace 'mosfet_benchmark\artifacts\large_parameter_sweep')).Path
$statePath = Join-Path $experiment 'state.json'
$transitionPath = Join-Path $experiment 'seed_transition.json'
$module = 'mosfet_benchmark.analysis.large_parameter_sweep'
$pythonExe = (Get-Command python.exe -ErrorAction Stop).Source
$initialState = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
if ($initialState.pid -ne $LegacyPid -or !$initialState.active) {
    throw 'The saved experiment state does not identify the runner to replace.'
}
$initialCase = Join-Path $experiment $initialState.active
$initialCheckpoint = Join-Path $initialCase 'resume.pt'
$checkpointTime = (Get-Item -LiteralPath $initialCheckpoint).LastWriteTimeUtc
$due = $checkpointTime.AddSeconds($initialState.monitor_interval_s + 45)
$transition = [ordered]@{
    status = 'waiting_for_checkpoint'
    pid = $PID
    original_pid = $LegacyPid
    seeds = $Seeds
    next_check_utc = $due.ToString('o')
    original_checkpoint_utc = $checkpointTime.ToString('o')
}

function Save-Transition {
    $transition | ConvertTo-Json | Set-Content -LiteralPath $transitionPath -Encoding UTF8
}

Save-Transition
try {
    while ($true) {
        $remaining = ($due - [DateTime]::UtcNow).TotalSeconds
        if ($remaining -gt 0) { Start-Sleep -Seconds ([int][Math]::Ceiling($remaining)) }
        $old = Get-CimInstance Win32_Process -Filter "ProcessId = $LegacyPid"
        if (!$old) {
            $transition['status'] = 'resuming_from_available_checkpoint'
            Save-Transition
            break
        }
        if ($old.Name -ne 'python.exe' -or $old.CommandLine -notmatch '-m mosfet_benchmark\.analysis\.large_parameter_sweep --run --hibernate\s*$') {
            throw 'The process ID no longer identifies the original one-seed runner.'
        }
        $checkpoint = Get-Item -LiteralPath $initialCheckpoint
        $firstCompleted = Test-Path -LiteralPath (Join-Path $initialCase 'result.json')
        if ($checkpoint.LastWriteTimeUtc -gt $checkpointTime -or $firstCompleted) {
            $process = Get-Process -Id $LegacyPid -ErrorAction Stop
            Stop-Process -InputObject $process -Force
            if (!$process.WaitForExit(15000)) { throw 'The original runner did not exit.' }
            $transition['checkpoint_utc'] = $checkpoint.LastWriteTimeUtc.ToString('o')
            $transition['status'] = 'checkpoint_ready'
            Save-Transition
            break
        }
        $due = $due.AddSeconds($initialState.monitor_interval_s)
        $transition['next_check_utc'] = $due.ToString('o')
        Save-Transition
    }

    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $stdout = Join-Path $experiment "run-$stamp-$Seeds-seeds.stdout.log"
    $stderr = Join-Path $experiment "run-$stamp-$Seeds-seeds.stderr.log"
    $launch = @{
        FilePath = $pythonExe
        ArgumentList = @('-m', $module, '--run', '--hibernate', '--seeds', "$Seeds", '--objective', 'composite')
        WorkingDirectory = $workspace
        RedirectStandardOutput = $stdout
        RedirectStandardError = $stderr
        WindowStyle = 'Hidden'
        PassThru = $true
    }
    $runner = Start-Process @launch
    $transition['status'] = 'started'
    $transition['runner_pid'] = $runner.Id
    $transition['started_utc'] = [DateTime]::UtcNow.ToString('o')
    $transition['stdout'] = $stdout
    $transition['stderr'] = $stderr
    Save-Transition
} catch {
    $transition['status'] = 'failed'
    $transition['error'] = $_.Exception.Message
    Save-Transition
    throw
}
