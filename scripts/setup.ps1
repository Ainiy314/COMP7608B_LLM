# Sets up the local dev environment: Python venv + deps, .env, frontend deps.
# Safe to re-run.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

function Test-CommandExists($name) {
    return [bool](Get-Command $name -ErrorAction SilentlyContinue)
}

Write-Host "== Adaptive Data Analysis Agent: setup ==" -ForegroundColor Cyan

# --- Python ---
$pythonCmd = $null
foreach ($candidate in @("py", "python")) {
    if (Test-CommandExists $candidate) { $pythonCmd = $candidate; break }
}
if (-not $pythonCmd) {
    Write-Error "Python was not found on PATH. Install Python 3.12+ (the pinned numpy/scipy require it) from https://www.python.org/downloads/ and re-run this script."
    exit 1
}
Write-Host "Using Python: $(& $pythonCmd --version)"

$venvPath = Join-Path $root ".venv"
if (-not (Test-Path $venvPath)) {
    Write-Host "Creating virtual environment at .venv ..."
    & $pythonCmd -m venv $venvPath
} else {
    Write-Host ".venv already exists, reusing it."
}

$venvPython = Join-Path $venvPath "Scripts\python.exe"
Write-Host "Installing Python dependencies ..."
& $venvPython -m pip install --upgrade pip --quiet
& $venvPython -m pip install -r (Join-Path $root "requirements.txt")

# --- .env ---
$envExample = Join-Path $root ".env.example"
$envFile = Join-Path $root ".env"
if ((-not (Test-Path $envFile)) -and (Test-Path $envExample)) {
    Copy-Item $envExample $envFile
    Write-Host "Created .env from .env.example (defaults to LLM_PROVIDER=mock; edit it to add a DeepSeek API key)."
}

# --- Node/npm (frontend) ---
if (-not (Test-CommandExists "npm")) {
    Write-Warning "npm was not found on PATH. Install Node.js 18+ from https://nodejs.org/ to run the frontend. Python/backend setup is otherwise complete."
} else {
    Write-Host "Using npm: $(npm --version)"
    Push-Location (Join-Path $root "frontend")
    try {
        Write-Host "Installing frontend dependencies ..."
        npm install
    } finally {
        Pop-Location
    }
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Run scripts\run.ps1 (or run.bat) to start the backend and frontend."
