param(
    [ValidatePattern("^(cpu|cu[0-9]+)$")]
    [string]$Torch = "cu128",
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$PSNativeCommandUseErrorActionPreference = $true

function Assert-NativeSuccess {
    if ($LASTEXITCODE -ne 0) { throw "Installation stopped: command exited with code $LASTEXITCODE" }
}

& $Python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 'Pass a Python 3.11 executable via -Python')"
Assert-NativeSuccess
& $Python -m venv .venv
Assert-NativeSuccess
& .\.venv\Scripts\python.exe -m pip install --upgrade pip wheel setuptools
Assert-NativeSuccess
if ($Torch -eq "cpu") {
    & .\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
} else {
    & .\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url "https://download.pytorch.org/whl/$Torch"
}
Assert-NativeSuccess
& .\.venv\Scripts\python.exe -c "import torch; assert tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])) >= (2, 6), 'Choose a PyTorch index providing torch >= 2.6 (cu128 or newer for your GPU).'"
Assert-NativeSuccess
& .\.venv\Scripts\python.exe -m pip install -e ".[nuscenes,train,dev]"
Assert-NativeSuccess
& .\.venv\Scripts\python.exe -m pip check
Assert-NativeSuccess
& .\.venv\Scripts\python.exe scripts\verify_setup.py
Assert-NativeSuccess
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1"
