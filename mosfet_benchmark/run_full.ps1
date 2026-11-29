param(
    [ValidateRange(1, 64)]
    [int]$Workers = 8,
    [string]$Root = (Join-Path $PSScriptRoot "artifacts"),
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$Root = [IO.Path]::GetFullPath($Root)
$full = Join-Path $Root "full"
New-Item -Path $full -ItemType Directory -Force | Out-Null
$log = Join-Path $full "execution.log"
$status = Join-Path $full "supervisor.json"

Add-Type @'
using System.Runtime.InteropServices;
public static class MosfetExecutionState {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
[MosfetExecutionState]::SetThreadExecutionState(2147483649) | Out-Null

function Write-Status([string]$State, [int]$Attempt, [int]$ExitCode) {
    @{
        state = $State
        attempt = $Attempt
        exit_code = $ExitCode
        supervisor_pid = $PID
        updated_utc = [DateTime]::UtcNow.ToString("o")
    } | ConvertTo-Json | Set-Content -LiteralPath $status -Encoding ASCII
}

$runCode = 1
$attempt = 0
$ErrorActionPreference = "Continue"
while ($attempt -lt 3 -and $runCode -ne 0) {
    $attempt++
    Write-Status "training" $attempt 0
    "[$([DateTime]::UtcNow.ToString('o'))] Starting or resuming attempt $attempt." | Add-Content -LiteralPath $log
    & $Python -m mosfet_benchmark --root $Root run --workers $Workers 2>&1 | ForEach-Object {
        [IO.File]::AppendAllText($log, "$_" + [Environment]::NewLine)
    }
    $runCode = $LASTEXITCODE
    if ($runCode -ne 0 -and $attempt -lt 3) {
        Write-Status "retrying" $attempt $runCode
        Start-Sleep -Seconds 30
    }
}
if ($runCode -ne 0) {
    Write-Status "training_failed" $attempt $runCode
    exit $runCode
}
Write-Status "reporting" $attempt 0
& $Python -m mosfet_benchmark --root $Root report 2>&1 | ForEach-Object {
    [IO.File]::AppendAllText($log, "$_" + [Environment]::NewLine)
}
$reportCode = $LASTEXITCODE
if ($reportCode -ne 0) {
    Write-Status "report_failed" $attempt $reportCode
    exit $reportCode
}
Write-Status "complete" $attempt 0
[MosfetExecutionState]::SetThreadExecutionState(2147483648) | Out-Null
