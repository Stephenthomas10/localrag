<#
.SYNOPSIS
    Cleans up old terminal log files, keeping only the last N days.

.DESCRIPTION
    Removes log files older than the specified retention period.
    Also removes empty date folders after cleanup.

.PARAMETER LogDir
    Base directory containing log files. Default: C:\D\edgedownloads\localrag\terminal_logs

.PARAMETER RetentionDays
    Number of days to keep. Default: 30

.PARAMETER WhatIf
    Show what would be deleted without actually deleting.

.EXAMPLE
    .\keep_last_30_days.ps1

.EXAMPLE
    .\keep_last_30_days.ps1 -RetentionDays 7 -WhatIf

.EXAMPLE
    .\keep_last_30_days.ps1 -RetentionDays 90
#>

[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$LogDir = "C:\D\edgedownloads\localrag\terminal_logs",

    [int]$RetentionDays = 30
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "Terminal Log Cleanup" -ForegroundColor Cyan
Write-Host "====================" -ForegroundColor Cyan
Write-Host "Log directory: $LogDir"
Write-Host "Retention: $RetentionDays days"
Write-Host ""

if (-not (Test-Path $LogDir)) {
    Write-Host "Log directory does not exist: $LogDir" -ForegroundColor Yellow
    exit 0
}

$CutoffDate = (Get-Date).AddDays(-$RetentionDays)
Write-Host "Removing files older than: $($CutoffDate.ToString('yyyy-MM-dd HH:mm:ss'))"
Write-Host ""

# Find old log files
$oldFiles = Get-ChildItem -Path $LogDir -Recurse -File -Filter "*.log" |
    Where-Object { $_.LastWriteTime -lt $CutoffDate }

$totalSize = 0
$deletedCount = 0

if ($oldFiles.Count -eq 0) {
    Write-Host "No files older than $RetentionDays days found." -ForegroundColor Green
} else {
    Write-Host "Found $($oldFiles.Count) files to remove:" -ForegroundColor Yellow
    Write-Host ""

    foreach ($file in $oldFiles) {
        $sizeKB = [math]::Round($file.Length / 1KB, 1)
        $totalSize += $file.Length

        if ($WhatIfPreference -or $PSCmdlet.ShouldProcess($file.FullName, "Delete")) {
            Write-Host "  [-] $($file.FullName) ($sizeKB KB, $($file.LastWriteTime.ToString('yyyy-MM-dd')))" -ForegroundColor DarkGray

            if (-not $WhatIfPreference) {
                Remove-Item $file.FullName -Force
                $deletedCount++
            }
        }
    }
}

# Remove empty date folders
Write-Host ""
Write-Host "Checking for empty folders..." -ForegroundColor Cyan

$emptyFolders = Get-ChildItem -Path $LogDir -Directory |
    Where-Object { (Get-ChildItem $_.FullName -File -Recurse).Count -eq 0 }

foreach ($folder in $emptyFolders) {
    if ($WhatIfPreference -or $PSCmdlet.ShouldProcess($folder.FullName, "Remove empty folder")) {
        Write-Host "  [-] Empty folder: $($folder.FullName)" -ForegroundColor DarkGray

        if (-not $WhatIfPreference) {
            Remove-Item $folder.FullName -Force -Recurse
        }
    }
}

# Summary
Write-Host ""
Write-Host "====================" -ForegroundColor Cyan
if ($WhatIfPreference) {
    Write-Host "DRY RUN - No files were deleted" -ForegroundColor Yellow
    Write-Host "Would delete: $($oldFiles.Count) files ($([math]::Round($totalSize / 1MB, 2)) MB)"
} else {
    Write-Host "Deleted: $deletedCount files ($([math]::Round($totalSize / 1MB, 2)) MB)" -ForegroundColor Green
}

# Show current disk usage
$remainingFiles = Get-ChildItem -Path $LogDir -Recurse -File -Filter "*.log" -ErrorAction SilentlyContinue
$remainingSize = ($remainingFiles | Measure-Object -Property Length -Sum).Sum
Write-Host "Remaining: $($remainingFiles.Count) files ($([math]::Round($remainingSize / 1MB, 2)) MB)"
Write-Host ""
