param([string]$Config = "configs/surround.yaml", [string]$Resume = "")
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Arguments = @("train.py", "--config", $Config)
if ($Resume) { $Arguments += @("--resume", $Resume) }
& .\.venv\Scripts\python.exe @Arguments


if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
