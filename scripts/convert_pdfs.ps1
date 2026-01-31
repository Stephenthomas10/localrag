# LocalRAG++ PDF Conversion Script
# Converts PDFs without building indices or running evaluation

param(
    [string]$PdfDir = "data/pdfs",
    [string]$OutDir = "data/outputs",
    [int]$Limit = 0,
    [string]$Mode = "auto",
    [string]$Config = "configs/default.yaml"
)

$ErrorActionPreference = "Stop"

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "LocalRAG++ PDF Conversion" -ForegroundColor Cyan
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

# Count PDFs
$pdfCount = (Get-ChildItem -Path $PdfDir -Filter "*.pdf" -ErrorAction SilentlyContinue).Count
if ($pdfCount -eq 0) {
    Write-Host "ERROR: No PDFs found in $PdfDir" -ForegroundColor Red
    exit 1
}

Write-Host "Found $pdfCount PDF(s)" -ForegroundColor Green
Write-Host "Mode: $Mode" -ForegroundColor White
Write-Host ""

# Build command
$cmd = "python -m src.main ingest-batch `"$PdfDir`" --out `"$OutDir`" --mode $Mode"

if ($Limit -gt 0) {
    $cmd += " --limit $Limit"
    Write-Host "Limiting to $Limit PDFs" -ForegroundColor Yellow
}

if (Test-Path $Config) {
    $cmd += " --config `"$Config`""
}

# Run conversion
$startTime = Get-Date
Invoke-Expression $cmd
$endTime = Get-Date
$duration = ($endTime - $startTime).TotalSeconds

Write-Host ""
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Conversion Complete!" -ForegroundColor Green
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Time: $([math]::Round($duration, 1)) seconds" -ForegroundColor Cyan
Write-Host "Outputs: $OutDir/runs/" -ForegroundColor White
