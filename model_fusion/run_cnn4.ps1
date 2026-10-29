param(
    [ValidateSet('check','prepare','extract','train','evaluate','export','all','predict')]
    [string]$Stage = 'all',
    [string]$Python = 'C:\Users\hp\.conda\envs\yolo\python.exe',
    [ValidateSet('auto','cpu','cuda')][string]$Device = 'auto',
    [int]$BatchSize = 8,
    [switch]$Smoke,
    [switch]$SkipExport,
    [string]$Image = '',
    [string]$RunDir = '',
    [string]$Config = '',
    [int]$Workers = 0
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$runArgs = @('-u', (Join-Path $PSScriptRoot 'run_cnn4.py'), '--stage', $Stage,
             '--device', $Device, '--workers', "$Workers")
if ($PSBoundParameters.ContainsKey('BatchSize')) { $runArgs += @('--batch-size', "$BatchSize") }
if ($Smoke) { $runArgs += '--smoke' }
if ($SkipExport) { $runArgs += '--skip-export' }
if ($Image) { $runArgs += @('--image', $Image) }
if ($RunDir) { $runArgs += @('--run-dir', $RunDir) }
if ($Config) { $runArgs += @('--config', $Config) }
& $Python @runArgs
if ($LASTEXITCODE -ne 0) { throw "CNN fusion stopped with exit code $LASTEXITCODE" }
