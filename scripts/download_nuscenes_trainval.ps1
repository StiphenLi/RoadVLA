param(
    [string]$Root = "data/nuscenes",
    [string]$ArchiveDir = "data/nuscenes-archives",
    [switch]$KeepArchives
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Arguments = @(
    "-m", "dataset.download_nuscenes_trainval",
    "--root", $Root,
    "--archive-dir", $ArchiveDir,
    "--cameras", "all"
)
if ($KeepArchives) { $Arguments += "--keep-archives" }
& .\.venv\Scripts\python.exe @Arguments

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
