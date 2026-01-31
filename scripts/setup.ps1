# LocalRAG++ Setup Script for Windows PowerShell
# This script installs all dependencies and sets up the environment

$ErrorActionPreference = "Stop"

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "LocalRAG++ Setup" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host ""

# Check Python version
Write-Host "Checking Python version..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python not found. Please install Python 3.10+" -ForegroundColor Red
    exit 1
}
Write-Host "Found: $pythonVersion" -ForegroundColor Green

# Check if venv exists
$venvPath = ".venv"
if (-not (Test-Path $venvPath)) {
    Write-Host ""
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv $venvPath
    Write-Host "Virtual environment created." -ForegroundColor Green
}

# Activate venv
Write-Host ""
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& "$venvPath\Scripts\Activate.ps1"

# Upgrade pip
Write-Host ""
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Install base dependencies
Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Installing base dependencies..." -ForegroundColor Cyan
Write-Host "Estimated time: 2-5 minutes" -ForegroundColor Yellow
Write-Host "=====================================" -ForegroundColor Cyan
$startTime = Get-Date
pip install -e ".[dev]"
$endTime = Get-Date
$duration = ($endTime - $startTime).TotalSeconds
Write-Host "Base dependencies installed in $([math]::Round($duration, 1)) seconds" -ForegroundColor Green

# Check for Tesseract
Write-Host ""
Write-Host "Checking for Tesseract OCR..." -ForegroundColor Yellow
$tesseractPath = Get-Command tesseract -ErrorAction SilentlyContinue
if ($tesseractPath) {
    $tesseractVersion = tesseract --version 2>&1 | Select-Object -First 1
    Write-Host "Found: $tesseractVersion" -ForegroundColor Green
} else {
    Write-Host "WARNING: Tesseract not found." -ForegroundColor Yellow
    Write-Host "OCR functionality will not work without Tesseract." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "To install Tesseract on Windows:" -ForegroundColor Cyan
    Write-Host "  Option 1: choco install tesseract" -ForegroundColor White
    Write-Host "  Option 2: Download from https://github.com/UB-Mannheim/tesseract/wiki" -ForegroundColor White
    Write-Host ""
}

# Check for Poppler (needed for pdf2image)
Write-Host ""
Write-Host "Checking for Poppler (pdf2image dependency)..." -ForegroundColor Yellow
$popplerPath = Get-Command pdftoppm -ErrorAction SilentlyContinue
if ($popplerPath) {
    Write-Host "Found: Poppler installed" -ForegroundColor Green
} else {
    Write-Host "WARNING: Poppler not found." -ForegroundColor Yellow
    Write-Host "PDF-to-image conversion (for OCR) requires Poppler." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "To install Poppler on Windows:" -ForegroundColor Cyan
    Write-Host "  Option 1: choco install poppler" -ForegroundColor White
    Write-Host "  Option 2: Download from https://github.com/oschwartz10612/poppler-windows/releases" -ForegroundColor White
    Write-Host "            Extract and add bin/ to your PATH" -ForegroundColor White
    Write-Host ""
}

# Optional: Install docling
Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Optional: Install Docling?" -ForegroundColor Cyan
Write-Host "Docling provides advanced PDF parsing with structure extraction." -ForegroundColor White
Write-Host "Estimated time: 2-4 minutes, Size: ~500MB" -ForegroundColor Yellow
Write-Host "=====================================" -ForegroundColor Cyan
$installDocling = Read-Host "Install Docling? (y/N)"
if ($installDocling -eq "y" -or $installDocling -eq "Y") {
    $startTime = Get-Date
    pip install docling
    $endTime = Get-Date
    $duration = ($endTime - $startTime).TotalSeconds
    Write-Host "Docling installed in $([math]::Round($duration, 1)) seconds" -ForegroundColor Green
}

# Optional: Install marker
Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Optional: Install Marker?" -ForegroundColor Cyan
Write-Host "Marker is good for math-heavy and complex layout PDFs." -ForegroundColor White
Write-Host "Estimated time: 3-6 minutes, Size: ~1.5GB (includes PyTorch)" -ForegroundColor Yellow
Write-Host "=====================================" -ForegroundColor Cyan
$installMarker = Read-Host "Install Marker? (y/N)"
if ($installMarker -eq "y" -or $installMarker -eq "Y") {
    $startTime = Get-Date
    pip install marker-pdf
    $endTime = Get-Date
    $duration = ($endTime - $startTime).TotalSeconds
    Write-Host "Marker installed in $([math]::Round($duration, 1)) seconds" -ForegroundColor Green
}

# Download embedding model
Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Downloading embedding model..." -ForegroundColor Cyan
Write-Host "Model: BAAI/bge-small-en-v1.5 (~130MB)" -ForegroundColor White
Write-Host "Estimated time: 1-5 minutes (depends on connection)" -ForegroundColor Yellow
Write-Host "=====================================" -ForegroundColor Cyan
$startTime = Get-Date
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
$endTime = Get-Date
$duration = ($endTime - $startTime).TotalSeconds
Write-Host "Model downloaded in $([math]::Round($duration, 1)) seconds" -ForegroundColor Green

# Verify installation
Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Verifying installation..." -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
python -m src.main info

Write-Host ""
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Setup Complete!" -ForegroundColor Green
Write-Host "=====================================" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. Place PDF files in: data/pdfs/" -ForegroundColor White
Write-Host "2. Create questions in: data/questions/questions.jsonl" -ForegroundColor White
Write-Host "3. Run quick mode: .\scripts\run_quick.ps1" -ForegroundColor White
Write-Host ""
Write-Host "Or activate venv and run commands directly:" -ForegroundColor Cyan
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "  python -m src.main --help" -ForegroundColor White
