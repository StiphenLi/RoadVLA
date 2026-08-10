param([string]$Config = "configs/base.yaml", [switch]$Overwrite)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$Arguments = @("-m", "dataset.preprocess_nuscenes", "--config", $Config)
if ($Overwrite) { $Arguments += "--overwrite" }
& .\.venv\Scripts\python.exe @Arguments

