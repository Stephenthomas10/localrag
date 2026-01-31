# LocalRAG++ Index Building Script
# Builds FAISS and BM25 indices from chunks

param(
    [string]$ChunksDir = "data/outputs/runs",
    [string]$OutDir = "data/outputs/indices",
    [string]$Model = "BAAI/bge-small-en-v1.5",
    [switch]$NoDense,
    [switch]$NoSparse,
    [string]$Config = "configs/default.yaml"
)

$ErrorActionPreference = "Stop"

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "LocalRAG++ Index Building" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host ""

# Check if venv exists
$venvPath = ".venv"
if (-not (Test-Path $venvPath)) {
    Write-Host "ERROR: Virtual environment not found." -ForegroundColor Red
    Write-Host "Run setup.ps1 first." -ForegroundColor Yellow
    exit 1
}

# Activate venv
& "$venvPath\Scripts\Activate.ps1"

# Check for chunks
if (-not (Test-Path $ChunksDir)) {
    Write-Host "ERROR: Chunks directory not found: $ChunksDir" -ForegroundColor Red
    Write-Host "Run convert_pdfs.ps1 first." -ForegroundColor Yellow
    exit 1
}

Write-Host "Embedding model: $Model" -ForegroundColor White
Write-Host "Dense index: $(if ($NoDense) { 'Disabled' } else { 'Enabled' })" -ForegroundColor White
Write-Host "Sparse index: $(if ($NoSparse) { 'Disabled' } else { 'Enabled' })" -ForegroundColor White
Write-Host ""

# Build command
$cmd = "python -m src.main build-index `"$ChunksDir`" --out `"$OutDir`" --model `"$Model`""

if ($NoDense) {
    $cmd += " --no-dense"
}

if ($NoSparse) {
    $cmd += " --no-sparse"
}

if (Test-Path $Config) {
    $cmd += " --config `"$Config`""
}

# Run index building
$startTime = Get-Date
Invoke-Expression $cmd
$endTime = Get-Date
$duration = ($endTime - $startTime).TotalSeconds

Write-Host ""
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Index Building Complete!" -ForegroundColor Green
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Time: $([math]::Round($duration, 1)) seconds" -ForegroundColor Cyan
Write-Host "Outputs: $OutDir/" -ForegroundColor White
