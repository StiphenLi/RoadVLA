param([string]$Root = "data/nuscenes", [switch]$KeepArchive)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$Arguments = @("-m", "dataset.download_nuscenes_mini", "--root", $Root)
if ($KeepArchive) { $Arguments += "--keep-archive" }
& .\.venv\Scripts\python.exe @Arguments

