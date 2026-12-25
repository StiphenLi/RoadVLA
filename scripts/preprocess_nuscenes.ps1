param([string]$Config = "configs/surround.yaml", [switch]$Overwrite)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Arguments = @("-m", "dataset.preprocess_nuscenes", "--config", $Config)
if ($Overwrite) { $Arguments += "--overwrite" }
& .\.venv\Scripts\python.exe @Arguments


if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
