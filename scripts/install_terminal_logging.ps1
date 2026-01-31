<#
.SYNOPSIS
    Installs automatic terminal logging to your PowerShell profile.

.DESCRIPTION
    This script:
    1. Creates the PowerShell profile if it doesn't exist
    2. Adds the terminal logging snippet to your profile
    3. Creates the log directory
    4. Verifies the installation

.PARAMETER Uninstall
    Remove the terminal logging from your profile

.PARAMETER LogDir
    Custom log directory (default: C:\D\edgedownloads\localrag\terminal_logs)

.EXAMPLE
    .\install_terminal_logging.ps1

.EXAMPLE
    .\install_terminal_logging.ps1 -Uninstall
#>

[CmdletBinding()]
param(
    [switch]$Uninstall,
    [string]$LogDir = "C:\D\edgedownloads\localrag\terminal_logs"
)

$ErrorActionPreference = "Stop"

# Marker comments to identify our code block
$StartMarker = "#region Terminal Auto-Logging (LocalRAG++)"
$EndMarker = "#endregion Terminal Auto-Logging"

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Terminal Logging Installation" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Show profile path
Write-Host "PowerShell Profile: $PROFILE" -ForegroundColor White
Write-Host "Log Directory: $LogDir" -ForegroundColor White
Write-Host ""

if ($Uninstall) {
    # ===== UNINSTALL =====
    Write-Host "Uninstalling terminal logging..." -ForegroundColor Yellow

    if (-not (Test-Path $PROFILE)) {
        Write-Host "Profile does not exist. Nothing to uninstall." -ForegroundColor Green
        exit 0
    }

    $profileContent = Get-Content $PROFILE -Raw -ErrorAction SilentlyContinue

    if ($profileContent -match [regex]::Escape($StartMarker)) {
        # Remove the logging block
        $pattern = "(?s)$([regex]::Escape($StartMarker)).*?$([regex]::Escape($EndMarker))"
        $newContent = $profileContent -replace $pattern, ""

        # Clean up extra blank lines
        $newContent = $newContent -replace "(\r?\n){3,}", "`n`n"
        $newContent = $newContent.Trim()

        Set-Content $PROFILE -Value $newContent -Encoding utf8

        Write-Host ""
        Write-Host "[OK] Terminal logging removed from profile." -ForegroundColor Green
        Write-Host ""
        Write-Host "Note: Existing log files in $LogDir were NOT deleted." -ForegroundColor Yellow
        Write-Host "To delete logs: Remove-Item '$LogDir' -Recurse" -ForegroundColor DarkGray
    } else {
        Write-Host "Terminal logging not found in profile. Nothing to remove." -ForegroundColor Yellow
    }

    Write-Host ""
    Write-Host "Restart your terminal for changes to take effect." -ForegroundColor Cyan
    exit 0
}

# ===== INSTALL =====

# Step 1: Create profile if missing
$profileDir = Split-Path $PROFILE -Parent
if (-not (Test-Path $profileDir)) {
    Write-Host "Creating profile directory: $profileDir" -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $profileDir -Force | Out-Null
}

if (-not (Test-Path $PROFILE)) {
    Write-Host "Creating new profile: $PROFILE" -ForegroundColor Yellow
    New-Item -ItemType File -Path $PROFILE -Force | Out-Null
}

# Step 2: Check if already installed
$profileContent = Get-Content $PROFILE -Raw -ErrorAction SilentlyContinue
if ($profileContent -match [regex]::Escape($StartMarker)) {
    Write-Host "[!] Terminal logging is already installed in your profile." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "To reinstall, first run: .\install_terminal_logging.ps1 -Uninstall" -ForegroundColor DarkGray
    exit 0
}

# Step 3: Create log directory
if (-not (Test-Path $LogDir)) {
    Write-Host "Creating log directory: $LogDir" -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

# Step 4: Build the logging snippet
$loggingSnippet = @"

$StartMarker
# Automatically logs all terminal sessions to disk.
# Installed by: install_terminal_logging.ps1
# To disable: Run install_terminal_logging.ps1 -Uninstall

`$global:TerminalLoggingEnabled = `$true

if (`$global:TerminalLoggingEnabled) {
    try {
        `$LogBaseDir = "$LogDir"
        `$DateFolder = Get-Date -Format "yyyy-MM-dd"
        `$Timestamp = Get-Date -Format "HHmmss"
        `$Hostname = `$env:COMPUTERNAME
        `$ShellType = if (`$PSVersionTable.PSEdition -eq 'Core') { 'pwsh' } else { 'powershell' }

        `$LogSubDir = Join-Path `$LogBaseDir `$DateFolder
        `$LogFile = "session_`${Timestamp}_`${Hostname}_`${ShellType}.log"
        `$global:TranscriptPath = Join-Path `$LogSubDir `$LogFile

        if (-not (Test-Path `$LogSubDir)) {
            New-Item -ItemType Directory -Path `$LogSubDir -Force | Out-Null
        }

        # Start transcript (handles already-running case)
        try { Stop-Transcript -ErrorAction Stop | Out-Null } catch { }
        Start-Transcript -Path `$global:TranscriptPath -Append | Out-Null

        if (-not `$global:TranscriptStarted) {
            `$global:TranscriptStarted = `$true
            Write-Host "[Transcript] `$global:TranscriptPath" -ForegroundColor DarkGray
        }
    } catch {
        Write-Host "[Transcript] Could not start: `$_" -ForegroundColor Yellow
    }
}

# Helper: Open latest log
function Open-LatestLog {
    `$latest = Get-ChildItem -Path "$LogDir" -Recurse -Filter "*.log" -EA SilentlyContinue |
              Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (`$latest) { code `$latest.FullName } else { Write-Host "No logs found" -ForegroundColor Yellow }
}

# Helper: List recent logs
function Get-RecentLogs { param([int]`$Count = 10)
    Get-ChildItem -Path "$LogDir" -Recurse -Filter "*.log" -EA SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First `$Count |
    Format-Table Name, LastWriteTime, @{N='KB';E={[math]::Round(`$_.Length/1KB,1)}}
}

# Helper: Get current transcript path
function Get-TranscriptPath {
    if (`$global:TranscriptPath) { `$global:TranscriptPath } else { "No active transcript" }
}
$EndMarker

"@

# Step 5: Append to profile
Add-Content -Path $PROFILE -Value $loggingSnippet -Encoding utf8

Write-Host ""
Write-Host "[OK] Terminal logging installed successfully!" -ForegroundColor Green
Write-Host ""
Write-Host "What's new:" -ForegroundColor Cyan
Write-Host "  - Every new terminal session will auto-log to disk"
Write-Host "  - Logs saved to: $LogDir\YYYY-MM-DD\"
Write-Host ""
Write-Host "New commands available:" -ForegroundColor Cyan
Write-Host "  Open-LatestLog      - Open most recent log in VS Code"
Write-Host "  Get-RecentLogs      - List recent log files"
Write-Host "  Get-TranscriptPath  - Show current session's log path"
Write-Host "  Stop-Transcript     - Stop logging for this session"
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "RESTART YOUR TERMINAL to activate logging" -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Offer to test immediately
$test = Read-Host "Start logging in THIS session now? (y/N)"
if ($test -eq 'y' -or $test -eq 'Y') {
    . $PROFILE
    Write-Host ""
    Write-Host "Logging started! Check: $global:TranscriptPath" -ForegroundColor Green
}
