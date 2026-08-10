param([string]$Config = "configs/base.yaml", [string]$Resume = "")
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$Arguments = @("train.py", "--config", $Config)
if ($Resume) { $Arguments += @("--resume", $Resume) }
& .\.venv\Scripts\python.exe @Arguments

