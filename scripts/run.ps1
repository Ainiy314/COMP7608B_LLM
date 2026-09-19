# Starts the FastAPI backend (http://localhost:8000) and the Vite dev
# server (http://localhost:5173) together. Ctrl+C stops both.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Error "Virtual environment not found at .venv. Run scripts\setup.ps1 (or setup.bat) first."
    exit 1
}

$frontendDir = Join-Path $root "frontend"
$frontendReady = Test-Path (Join-Path $frontendDir "node_modules")
if (-not $frontendReady) {
    Write-Warning "frontend\node_modules not found -- starting backend only. Run scripts\setup.ps1 to install frontend dependencies."
}

Write-Host "Starting backend (FastAPI/uvicorn) on http://localhost:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath $venvPython `
    -ArgumentList "-m", "uvicorn", "backend.api.main:app", "--reload", "--port", "8000" `
    -WorkingDirectory $root -PassThru -NoNewWindow

$frontend = $null
if ($frontendReady) {
    Write-Host "Starting frontend (Vite) on http://localhost:5173 ..." -ForegroundColor Cyan
    # npm on Windows is npm.cmd, a batch-file shim; Start-Process -FilePath
    # can't exec it directly (CreateProcess isn't a Win32 EXE loader for
    # .cmd) and fails with "%1 is not a valid Win32 application". Routing
    # through cmd.exe /c lets cmd resolve and run the shim correctly.
    $frontend = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm run dev" `
        -WorkingDirectory $frontendDir -PassThru -NoNewWindow
}

Write-Host ""
Write-Host "Backend:  http://localhost:8000/api/health" -ForegroundColor Green
if ($frontend) { Write-Host "Frontend: http://localhost:5173" -ForegroundColor Green }
Write-Host "Press Ctrl+C to stop." -ForegroundColor Yellow

try {
    $ids = @($backend.Id)
    if ($frontend) { $ids += $frontend.Id }
    Wait-Process -Id $ids
} finally {
    # `uvicorn --reload` and `npm run dev` are each a whole process tree
    # (reload supervisor -> worker; cmd.exe -> npm's node -> vite's node),
    # not a single process. Stop-Process on just the top PID leaves the
    # children (the ones actually holding :8000/:5173) running as orphans,
    # so the *next* run.ps1 fails to bind those ports. taskkill /T kills
    # the whole tree.
    Write-Host "Stopping..." -ForegroundColor Yellow
    foreach ($proc in @($backend, $frontend)) {
        if ($null -eq $proc) { continue }
        taskkill /PID $proc.Id /T /F 2>$null | Out-Null
    }
}
