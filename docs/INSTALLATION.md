# Installation

Use Python 3.11, Git and [Git LFS](https://git-lfs.com/). The reference run used Windows, Python 3.11.18, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128 and a GeForce RTX 4090. Check the driver with `nvidia-smi`. Use a [compatible PyTorch build](https://pytorch.org/get-started/previous-versions/) for your hardware. The scripts pin the tested pair.

## Windows with PowerShell

The following optional block keeps the virtual environment, model caches and temporary files on D. Run the environment settings again in a new terminal before downloading or running the model. Substitute another drive as needed.

```powershell
$ErrorActionPreference = 'Stop'
$cache = 'D:\RoadVLA-cache'
$env:TEMP = $env:TMP = $env:TMPDIR = 'D:\temp'
$env:PIP_CACHE_DIR = "$cache\pip"
$env:CONDA_PKGS_DIRS = "$cache\conda"
$env:HF_HOME = "$cache\hf"
$env:HF_HUB_CACHE = "$cache\hf\hub"
$env:TORCH_HOME = "$cache\torch"
$env:CUDA_CACHE_PATH = "$cache\cuda"
$env:MPLCONFIGDIR = "$cache\mpl"
$env:XDG_CACHE_HOME = $cache
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force -Path $env:TEMP,$cache | Out-Null
Set-Location D:\
```

If you have Conda and need a Python 3.11 interpreter, create it once. Skip this step if a suitable interpreter is already available.

```powershell
conda create --prefix D:\RoadVLA-python python=3.11 -y
conda activate D:\RoadVLA-python
```

Clone once. For an existing checkout, enter its root directly. Windows setup accepts an absolute path to Python and does not require the Windows Python launcher.

```powershell
git lfs install
git clone https://github.com/StiphenLi/RoadVLA.git D:\RoadVLA
Set-Location D:\RoadVLA
.\scripts\setup.ps1 -Python (Get-Command python.exe).Source -Torch cu128
.\.venv\Scripts\Activate.ps1
```

In a new shell, activate the existing virtual environment or substitute `& 'D:\RoadVLA\.venv\Scripts\python.exe'` for `python`. If script execution is restricted use the manual commands below with the virtual environment executable. CPU development is available with `-Torch cpu`.

## Linux

```bash
git lfs install
git clone https://github.com/StiphenLi/RoadVLA.git
cd RoadVLA
PYTHON_BIN=python3.11 bash scripts/setup.sh
source .venv/bin/activate
```

For CPU-only development use `TORCH_INDEX=https://download.pytorch.org/whl/cpu PYTHON_BIN=python3.11 bash scripts/setup.sh`.

## Manual setup

Create a virtual environment with `python -m venv .venv`, activate it, then run the following commands. The `nuscenes` extra installs preprocessing dependencies. The `train` and `dev` extras provide training and quality tools.

```sh
python -m pip install --upgrade pip wheel setuptools
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[nuscenes,train,dev]"
python -m pip check
```

[Windows environment snapshot](../requirements-reproduction-windows.txt) records package versions from the run. Use the editable project install for normal setup. To reproduce that environment closely, install the CUDA pair first and use the snapshot as constraints with `python -m pip install -c requirements-reproduction-windows.txt -e ".[nuscenes,train,dev]"`.

## Weights and checks

```sh
python -m scripts.download_models
python -m scripts.download_published_checkpoint
python -m scripts.verify_setup --config configs/surround.yaml --require-cuda
python -c "import torch; x=torch.ones(128,128,device='cuda'); print(torch.cuda.get_device_name(0), (x @ x)[0,0].item())"
```

The CUDA check should print the GPU name and 128.0. Skip the last command and omit `--require-cuda` on CPU. A dataset warning is expected before [preparing the data](DATASET.md). For offline use after caching the backbones set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `USE_HUB_KERNELS=0`.

## Development checks

```sh
python -m ruff check .
python -m mypy .
python -m unittest discover -s tests -v
python -m scripts.download_published_checkpoint --verify-only
```

The offline tests use small fixtures. Run the [example](../README.md#run-the-example) to check the trained network and [training preflight](TRAINING.md) to check real nuScenes inputs.
