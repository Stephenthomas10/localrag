#region Terminal Auto-Logging (LocalRAG++)
# This snippet auto-starts transcript logging for every PowerShell session.
# Add this to your $PROFILE or source it from there.
#
# To disable: Remove or comment out this block in your $PROFILE
# To check status: $global:TranscriptPath
#
# Captures: All commands typed, all output, prompts, errors
# Does NOT capture: Passwords typed in Read-Host -AsSecureString (they're masked)

$global:TerminalLoggingEnabled = $true

if ($global:TerminalLoggingEnabled) {
    try {
        # Configuration
        $LogBaseDir = "C:\D\edgedownloads\localrag\terminal_logs"
        $RetentionDays = 30

        # Build log path: YYYY-MM-DD\session_HHMMSS_hostname_shell.log
        $DateFolder = Get-Date -Format "yyyy-MM-dd"
        $Timestamp = Get-Date -Format "HHmmss"
        $Hostname = $env:COMPUTERNAME
        $ShellType = if ($PSVersionTable.PSEdition -eq 'Core') { 'pwsh' } else { 'powershell' }

        $LogDir = Join-Path $LogBaseDir $DateFolder
        $LogFile = "session_${Timestamp}_${Hostname}_${ShellType}.log"
        $global:TranscriptPath = Join-Path $LogDir $LogFile

        # Create directory if missing
        if (-not (Test-Path $LogDir)) {
            New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
        }

        # Check if transcript is already running (avoid duplicate starts)
        $transcriptRunning = $false
        try {
            # This will throw if no transcript is running
            Stop-Transcript -ErrorAction Stop | Out-Null
            Start-Transcript -Path $global:TranscriptPath -Append | Out-Null
            $transcriptRunning = $true
        } catch {
            # No transcript was running, start fresh
            Start-Transcript -Path $global:TranscriptPath -Append | Out-Null
        }

        # Print confirmation (only once)
        if (-not $global:TranscriptStarted) {
            $global:TranscriptStarted = $true
            Write-Host ""
            Write-Host "[Transcript] Logging to: $global:TranscriptPath" -ForegroundColor DarkGray
            Write-Host "[Transcript] To stop: Stop-Transcript" -ForegroundColor DarkGray
            Write-Host ""
        }

    } catch {
        # Gracefully handle restricted environments (e.g., some CI systems)
        Write-Host "[Transcript] Could not start logging: $_" -ForegroundColor Yellow
        $global:TranscriptPath = $null
    }
}

# Helper function: Open latest log
function Open-LatestLog {
    $LogBaseDir = "C:\D\edgedownloads\localrag\terminal_logs"
    $latest = Get-ChildItem -Path $LogBaseDir -Recurse -Filter "*.log" -ErrorAction SilentlyContinue |
              Sort-Object LastWriteTime -Descending |
              Select-Object -First 1

    if ($latest) {
        Write-Host "Opening: $($latest.FullName)" -ForegroundColor Cyan
        code $latest.FullName  # Or: notepad $latest.FullName
    } else {
        Write-Host "No log files found in $LogBaseDir" -ForegroundColor Yellow
    }
}

# Helper function: List recent logs
function Get-RecentLogs {
    param([int]$Count = 10)

    $LogBaseDir = "C:\D\edgedownloads\localrag\terminal_logs"
    Get-ChildItem -Path $LogBaseDir -Recurse -Filter "*.log" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First $Count |
        Format-Table Name, LastWriteTime, @{N='Size(KB)';E={[math]::Round($_.Length/1KB,1)}} -AutoSize
}

# Helper function: Get current transcript path
function Get-TranscriptPath {
    if ($global:TranscriptPath -and (Test-Path $global:TranscriptPath)) {
        Write-Host "Current transcript: $global:TranscriptPath" -ForegroundColor Green
        return $global:TranscriptPath
    } else {
        Write-Host "No active transcript" -ForegroundColor Yellow
        return $null
    }
}

#endregion Terminal Auto-Logging
