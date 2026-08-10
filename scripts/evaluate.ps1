param(
    [string]$Config = "configs/base.yaml",
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [ValidateSet("train", "val", "test")][string]$Split = "test"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
& .\.venv\Scripts\python.exe evaluate.py --config $Config --checkpoint $Checkpoint --split $Split

