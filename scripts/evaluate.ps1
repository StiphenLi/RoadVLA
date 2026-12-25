param(
    [string]$Config = "configs/surround.yaml",
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [ValidateSet("train", "val", "test")][string]$Split = "test"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
& .\.venv\Scripts\python.exe evaluate.py --config $Config --checkpoint $Checkpoint --split $Split


if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
