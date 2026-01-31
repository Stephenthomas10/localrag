# LocalRAG++ Full Benchmark Script
# Runs the complete benchmark with all PDFs and questions

$ErrorActionPreference = "Stop"

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "LocalRAG++ Full Benchmark" -ForegroundColor Cyan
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

# Count PDFs and questions
$pdfDir = "data/pdfs"
$questionsFile = "data/questions/questions.jsonl"

$pdfCount = (Get-ChildItem -Path $pdfDir -Filter "*.pdf" -ErrorAction SilentlyContinue).Count
$questionCount = 0
if (Test-Path $questionsFile) {
    $questionCount = (Get-Content $questionsFile | Measure-Object -Line).Lines
}

Write-Host "Dataset:" -ForegroundColor Yellow
Write-Host "  PDFs: $pdfCount" -ForegroundColor White
Write-Host "  Questions: $questionCount" -ForegroundColor White
Write-Host ""

# Estimate time
$estIngestion = $pdfCount * 30  # 30 sec per PDF average
$estChunks = $pdfCount * 50  # 50 chunks per PDF
$estIndexing = $estChunks * 0.025  # 0.025 sec per chunk for embedding
$estEval = $questionCount * 0.15  # 0.15 sec per question
$totalEst = $estIngestion + $estIndexing + $estEval

Write-Host "Time Estimate:" -ForegroundColor Yellow
Write-Host "  Ingestion:  ~$([math]::Round($estIngestion / 60, 0)) minutes" -ForegroundColor White
Write-Host "  Indexing:   ~$([math]::Round($estIndexing / 60, 0)) minutes" -ForegroundColor White
Write-Host "  Evaluation: ~$([math]::Round($estEval / 60, 0)) minutes" -ForegroundColor White
Write-Host "  TOTAL:      ~$([math]::Round($totalEst / 60, 0)) minutes" -ForegroundColor Cyan
Write-Host ""

$confirm = Read-Host "Continue? (y/N)"
if ($confirm -ne "y" -and $confirm -ne "Y") {
    Write-Host "Aborted." -ForegroundColor Yellow
    exit 0
}

$startTime = Get-Date
$runId = Get-Date -Format "yyyyMMdd_HHmmss"

# Step 1: Ingest all PDFs
Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Step 1: Ingesting PDFs" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan

python -m src.main ingest-batch `
    $pdfDir `
    --out data/outputs `
    --config configs/default.yaml

# Step 2: Build indices
Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Step 2: Building Indices" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan

python -m src.main build-index `
    data/outputs/runs `
    --out data/outputs/indices `
    --config configs/default.yaml

# Step 3: Run evaluation
Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Step 3: Running Evaluation" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan

if (Test-Path $questionsFile) {
    python -m src.main eval `
        $questionsFile `
        --index-dir data/outputs/indices `
        --out data/outputs/eval `
        --config configs/default.yaml
} else {
    Write-Host "Skipping evaluation: questions file not found" -ForegroundColor Yellow
}

# Step 4: Run ablations (optional)
Write-Host ""
$runAblations = Read-Host "Run ablation studies? (y/N)"
if ($runAblations -eq "y" -or $runAblations -eq "Y") {
    Write-Host ""
    Write-Host "=====================================" -ForegroundColor Cyan
    Write-Host "Step 4: Running Ablations" -ForegroundColor Cyan
    Write-Host "=====================================" -ForegroundColor Cyan

    python -m src.main ablations `
        $pdfDir `
        $questionsFile `
        --out data/outputs/ablations `
        --config configs/default.yaml
}

$endTime = Get-Date
$duration = ($endTime - $startTime).TotalSeconds

Write-Host ""
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Full Benchmark Complete!" -ForegroundColor Green
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Total time: $([math]::Round($duration, 1)) seconds ($([math]::Round($duration / 60, 1)) minutes)" -ForegroundColor Cyan
Write-Host ""
Write-Host "Outputs:" -ForegroundColor Yellow
Write-Host "  data/outputs/runs/        : Per-PDF extraction results" -ForegroundColor White
Write-Host "  data/outputs/indices/     : FAISS and BM25 indices" -ForegroundColor White
Write-Host "  data/outputs/eval/        : Evaluation metrics" -ForegroundColor White
Write-Host "  data/outputs/ablations/   : Ablation comparison" -ForegroundColor White
