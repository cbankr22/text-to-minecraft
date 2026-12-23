# One-time setup for the Obsidian GPU server: a Python 3.11 environment and a pinned copy of TRELLIS.
# Needs Windows, git, Python 3.11 (https://www.python.org/downloads/) and an NVIDIA GPU. Safe to run again.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv_teacher\Scripts\python.exe'
$trellis = Join-Path $root 'data\teacher\TRELLIS'
$commit = '193e0502b5cb3eb5997ec457d5340e95d09b158e'

function Invoke-Step([string]$name, [scriptblock]$command) {
    Write-Host "== $name"
    & $command
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit code $LASTEXITCODE)" }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'git is not installed: https://git-scm.com/download/win' }
if (-not (Test-Path $python)) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Python 3.11 is not installed: https://www.python.org/downloads/' }
    Invoke-Step 'Create the Python 3.11 environment' { py -3.11 -m venv (Join-Path $root '.venv_teacher') }
}
Invoke-Step 'Install packages (several GB)' { & $python -m pip install -r (Join-Path $root 'requirements-obsidian.txt') }
if (-not (Test-Path (Join-Path $trellis '.git'))) {
    Invoke-Step 'Download TRELLIS' { git clone https://github.com/microsoft/TRELLIS.git $trellis }
    Invoke-Step 'Select the tested TRELLIS version' { git -C $trellis checkout --quiet $commit }
}
Invoke-Step 'Download the TRELLIS submodules' { git -C $trellis submodule update --init --recursive }
Invoke-Step 'Check the GPU' { & $python -c "import torch, sys; ok = torch.cuda.is_available(); print(torch.cuda.get_device_name(0) if ok else 'No CUDA GPU found'); sys.exit(not ok)" }
Write-Host 'Ready. Start the server with scripts\start_obsidian.ps1. The first start downloads the model weights.'
