# LocalRAG++ Evaluation Script
# Runs evaluation on a question set

param(
    [string]$Questions = "data/questions/questions.jsonl",
    [string]$IndexDir = "data/outputs/indices",
    [string]$OutDir = "data/outputs/eval",
    [int]$K = 10,
    [string]$Mode = "hybrid",
    [string]$Config = "configs/default.yaml"
)

$ErrorActionPreference = "Stop"

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "LocalRAG++ Evaluation" -ForegroundColor Cyan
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

# Check for questions
if (-not (Test-Path $Questions)) {
    Write-Host "ERROR: Questions file not found: $Questions" -ForegroundColor Red
    exit 1
}

# Check for indices
if (-not (Test-Path $IndexDir)) {
    Write-Host "ERROR: Index directory not found: $IndexDir" -ForegroundColor Red
    Write-Host "Run build_index.ps1 first." -ForegroundColor Yellow
    exit 1
}

$questionCount = (Get-Content $Questions | Measure-Object -Line).Lines
Write-Host "Questions: $questionCount" -ForegroundColor White
Write-Host "Top-K: $K" -ForegroundColor White
Write-Host "Mode: $Mode" -ForegroundColor White
Write-Host ""

# Build command
$cmd = "python -m src.main eval `"$Questions`" --index-dir `"$IndexDir`" --out `"$OutDir`" --k $K --mode $Mode"

if (Test-Path $Config) {
    $cmd += " --config `"$Config`""
}

# Run evaluation
$startTime = Get-Date
Invoke-Expression $cmd
$endTime = Get-Date
$duration = ($endTime - $startTime).TotalSeconds

Write-Host ""
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Evaluation Complete!" -ForegroundColor Green
Write-Host "=====================================" -ForegroundColor Green
Write-Host "Time: $([math]::Round($duration, 1)) seconds" -ForegroundColor Cyan
Write-Host ""
Write-Host "Results:" -ForegroundColor Yellow
Write-Host "  $OutDir/metrics.json      : Aggregated metrics" -ForegroundColor White
Write-Host "  $OutDir/per_q_results.jsonl : Per-question results" -ForegroundColor White
Write-Host "  $OutDir/latency.csv        : Latency statistics" -ForegroundColor White
