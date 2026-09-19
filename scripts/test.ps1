# Runs the Python test suite. Extra args are forwarded to pytest, e.g.
#   scripts\test.ps1 -k selector

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Error "Virtual environment not found at .venv. Run scripts\setup.ps1 (or setup.bat) first."
    exit 1
}

& $venvPython -m pytest @args
exit $LASTEXITCODE
