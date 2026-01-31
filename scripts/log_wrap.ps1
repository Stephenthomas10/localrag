<#
.SYNOPSIS
    Wraps any command and logs all output (stdout + stderr) to a timestamped file.

.DESCRIPTION
    Runs the specified command while:
    - Displaying output to console in real-time
    - Saving all output to a timestamped log file
    - Capturing both stdout and stderr
    - Recording the command, timing, and exit code

.PARAMETER Command
    The command and arguments to run. Everything after '--' is treated as the command.

.EXAMPLE
    .\scripts\log_wrap.ps1 -- .\scripts\run_quick.ps1

.EXAMPLE
    .\scripts\log_wrap.ps1 -- python -m src.main ingest data\pdfs\example.pdf

.EXAMPLE
    .\scripts\log_wrap.ps1 -LogDir "C:\custom\logs" -- npm run build

.NOTES
    Logs are saved to: C:\D\edgedownloads\localrag\terminal_logs\YYYY-MM-DD\wrap_HHMMSS_<command>.log
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Command,

    [string]$LogDir = "C:\D\edgedownloads\localrag\terminal_logs",

    [switch]$NoTimestamp,

    [switch]$Quiet
)

# Handle '--' separator
$actualCommand = @()
$foundSeparator = $false
foreach ($arg in $Command) {
    if ($arg -eq '--' -and -not $foundSeparator) {
        $foundSeparator = $true
        continue
    }
    if ($foundSeparator -or $actualCommand.Count -gt 0 -or $arg -ne '--') {
        $actualCommand += $arg
    }
}

# If no separator found, use all args as command
if (-not $foundSeparator -and $actualCommand.Count -eq 0) {
    $actualCommand = $Command
}

if ($actualCommand.Count -eq 0) {
    Write-Host "Usage: .\log_wrap.ps1 -- <command> [args...]" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Examples:" -ForegroundColor Cyan
    Write-Host "  .\scripts\log_wrap.ps1 -- .\scripts\run_quick.ps1"
    Write-Host "  .\scripts\log_wrap.ps1 -- python -m src.main ingest data\pdfs\test.pdf"
    Write-Host "  .\scripts\log_wrap.ps1 -- npm run build"
    exit 1
}

# Build log file path
$DateFolder = Get-Date -Format "yyyy-MM-dd"
$Timestamp = Get-Date -Format "HHmmss"

# Sanitize command name for filename
$CommandName = ($actualCommand[0] -replace '[\\/:*?"<>|]', '_' -replace '\.ps1$', '' -replace '\.py$', '')
$CommandName = Split-Path $CommandName -Leaf
if ($CommandName.Length -gt 30) {
    $CommandName = $CommandName.Substring(0, 30)
}

$LogSubDir = Join-Path $LogDir $DateFolder
$LogFile = "wrap_${Timestamp}_${CommandName}.log"
$LogPath = Join-Path $LogSubDir $LogFile

# Create directory
if (-not (Test-Path $LogSubDir)) {
    New-Item -ItemType Directory -Path $LogSubDir -Force | Out-Null
}

# Build the full command string
$FullCommand = ($actualCommand -join ' ')

# Write header
$Header = @"
================================================================================
LOG WRAP - Command Execution Log
================================================================================
Timestamp:  $(Get-Date -Format "yyyy-MM-dd HH:mm:ss")
Host:       $env:COMPUTERNAME
User:       $env:USERNAME
Directory:  $(Get-Location)
Command:    $FullCommand
Log File:   $LogPath
================================================================================

"@

# Write header to log file
$Header | Out-File -FilePath $LogPath -Encoding utf8

if (-not $Quiet) {
    Write-Host ""
    Write-Host "[log_wrap] Command: $FullCommand" -ForegroundColor Cyan
    Write-Host "[log_wrap] Log: $LogPath" -ForegroundColor DarkGray
    Write-Host ""
}

# Run the command and capture output
$StartTime = Get-Date
$ExitCode = 0

try {
    # Use Invoke-Expression with Tee-Object to capture and display
    # We need to handle this carefully to capture stderr too

    $TempErrFile = [System.IO.Path]::GetTempFileName()

    # Build a script block that runs the command
    $scriptContent = @"
`$ErrorActionPreference = 'Continue'
& $($actualCommand[0]) $($actualCommand[1..($actualCommand.Count-1)] -join ' ') 2>&1
"@

    # Execute and tee output
    $output = Invoke-Expression $scriptContent 2>&1 | ForEach-Object {
        $line = $_

        # Determine the type and format accordingly
        if ($_ -is [System.Management.Automation.ErrorRecord]) {
            $lineText = $_.ToString()
            Write-Host $lineText -ForegroundColor Red
        } else {
            $lineText = $_.ToString()
            Write-Host $lineText
        }

        # Add timestamp if requested
        if (-not $NoTimestamp) {
            $ts = Get-Date -Format "HH:mm:ss"
            "[$ts] $lineText"
        } else {
            $lineText
        }
    }

    # Write output to log
    if ($output) {
        $output | Out-File -FilePath $LogPath -Encoding utf8 -Append
    }

    $ExitCode = $LASTEXITCODE
    if ($null -eq $ExitCode) { $ExitCode = 0 }

} catch {
    $errorMsg = "ERROR: $_"
    Write-Host $errorMsg -ForegroundColor Red
    $errorMsg | Out-File -FilePath $LogPath -Encoding utf8 -Append
    $ExitCode = 1
}

$EndTime = Get-Date
$Duration = $EndTime - $StartTime

# Write footer
$Footer = @"

================================================================================
END OF LOG
================================================================================
Exit Code:  $ExitCode
Duration:   $($Duration.ToString('hh\:mm\:ss\.fff'))
Ended:      $(Get-Date -Format "yyyy-MM-dd HH:mm:ss")
================================================================================
"@

$Footer | Out-File -FilePath $LogPath -Encoding utf8 -Append

if (-not $Quiet) {
    Write-Host ""
    if ($ExitCode -eq 0) {
        Write-Host "[log_wrap] Completed successfully in $($Duration.ToString('hh\:mm\:ss'))" -ForegroundColor Green
    } else {
        Write-Host "[log_wrap] Failed with exit code $ExitCode in $($Duration.ToString('hh\:mm\:ss'))" -ForegroundColor Red
    }
    Write-Host "[log_wrap] Log saved: $LogPath" -ForegroundColor DarkGray
    Write-Host ""
}

exit $ExitCode
