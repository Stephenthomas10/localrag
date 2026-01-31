# LocalRAG++ Quick Mode Script
# Runs the full pipeline on a small subset with caching and page caps

<#
.SYNOPSIS
    Run LocalRAG++ quick mode for fast validation.

.DESCRIPTION
    Runs the full pipeline on a small subset with caching, page caps, and timeouts.
    Target completion: 3-4 minutes.

.PARAMETER MaxPages
    Maximum pages to process per PDF. Default 25.

.PARAMETER MaxSeconds
    Hard timeout per PDF in seconds. Default 240.

.PARAMETER PdfLimit
    Maximum PDFs to process. Default 3.

.PARAMETER MaxQuestions
    Maximum questions to evaluate (0 = all). Default 20.

.PARAMETER ForceReingest
    Skip cache and re-process all PDFs.

.EXAMPLE
    .\run_quick.ps1
    Runs quick mode with defaults.

.EXAMPLE
    .\run_quick.ps1 -MaxQuestions 0
    Evaluates all questions instead of just 20.

.EXAMPLE
    .\run_quick.ps1 -MaxPages 10 -MaxQuestions 50 -ForceReingest
    Process 10 pages per PDF, evaluate 50 questions, force re-ingestion.
#>
param(
    [int]$MaxPages = 25,
    [int]$MaxSeconds = 240,
    [int]$PdfLimit = 3,
    [int]$MaxQuestions = 20,
    [switch]$ForceReingest
)

$ErrorActionPreference = "Stop"

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "LocalRAG++ Quick Mode" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Settings:" -ForegroundColor White
Write-Host "  - Max PDFs: $PdfLimit" -ForegroundColor White
Write-Host "  - Max pages/PDF: $MaxPages" -ForegroundColor White
Write-Host "  - Max seconds/PDF: $MaxSeconds" -ForegroundColor White
Write-Host "  - Max questions: $(if ($MaxQuestions -eq 0) { 'all' } else { $MaxQuestions })" -ForegroundColor White
Write-Host "  - Cache reuse: $(if ($ForceReingest) { 'disabled' } else { 'enabled' })" -ForegroundColor White
Write-Host ""
Write-Host "Target time: 3-4 minutes" -ForegroundColor Yellow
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

# Check for PDFs
$pdfDir = "data/pdfs"
if (-not (Test-Path $pdfDir)) {
    New-Item -ItemType Directory -Path $pdfDir -Force | Out-Null
}

$pdfCount = (Get-ChildItem -Path $pdfDir -Filter "*.pdf" -ErrorAction SilentlyContinue).Count
if ($pdfCount -eq 0) {
    Write-Host "WARNING: No PDFs found in $pdfDir" -ForegroundColor Yellow
    Write-Host "Please add at least one PDF file to continue." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "You can download sample PDFs from:" -ForegroundColor Cyan
    Write-Host "  - https://arxiv.org (research papers)" -ForegroundColor White
    Write-Host "  - Any public PDF document" -ForegroundColor White
    exit 1
}

Write-Host "Found $pdfCount PDF(s) in $pdfDir" -ForegroundColor Green
Write-Host ""

# Build command arguments
$args = @(
    "-m", "src.main", "quick",
    "--pdf-dir", $pdfDir,
    "--questions", "data/questions/questions.jsonl",
    "--out", "data/outputs",
    "--max-pages", $MaxPages,
    "--max-seconds", $MaxSeconds,
    "--pdf-limit", $PdfLimit,
    "--max-questions", $MaxQuestions,
    "--config", "configs/quick.yaml"
)

if ($ForceReingest) {
    $args += "--force-reingest"
}

# Run quick mode
$startTime = Get-Date

python @args

$endTime = Get-Date
$duration = ($endTime - $startTime).TotalSeconds

Write-Host ""
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Quick Mode Complete!" -ForegroundColor Green
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Total time: $([math]::Round($duration, 1)) seconds ($([math]::Round($duration / 60, 1)) minutes)" -ForegroundColor Cyan
Write-Host ""
Write-Host "Outputs saved to: data/outputs/" -ForegroundColor White
Write-Host "  - runs/      : Per-PDF extraction results + run_meta.json" -ForegroundColor White
Write-Host "  - indices/   : FAISS and BM25 indices" -ForegroundColor White
Write-Host "  - eval/      : Evaluation metrics" -ForegroundColor White
Write-Host ""
Write-Host "Cache tip: Run again to see cache hits (faster)" -ForegroundColor Yellow
Write-Host "Force refresh: .\scripts\run_quick.ps1 -ForceReingest" -ForegroundColor Yellow
