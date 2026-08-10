param(
    [ValidateSet("cpu", "cu121", "cu124")]
    [string]$Torch = "cu121",
    [string]$Python = "py"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

& $Python -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip wheel setuptools
if ($Torch -eq "cpu") {
    & .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
} else {
    & .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Torch"
}
& .\.venv\Scripts\python.exe -m pip install -e ".[nuscenes,train,dev]"
& .\.venv\Scripts\python.exe scripts\verify_setup.py
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1"

