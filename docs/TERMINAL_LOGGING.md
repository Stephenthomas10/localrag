# Terminal Logging Guide

Complete guide for automatic terminal logging on Windows PowerShell.

## Overview

| Option | Scope | Auto-Start | Captures | Best For |
|--------|-------|------------|----------|----------|
| **A: VS Code** | VS Code only | Manual* | Output only | Quick debugging |
| **B: Profile** | All terminals | Yes | Commands + Output | Always-on logging |
| **C: Wrapper** | Per-command | Explicit | Command output | CI/scripts |

*Can be automated with workarounds

---

## Option A: VS Code Terminal Logging

### What It Captures
- Terminal output (stdout)
- NOT commands you type (input)
- NOT stderr reliably

### How to Enable (Manual)
1. Open VS Code terminal
2. Press `Ctrl+Shift+P`
3. Type: `Terminal: Start Logging`
4. Choose a file location

### How to Stop
- `Ctrl+Shift+P` → `Terminal: Stop Logging`
- Or close the terminal

### Log Location
- You choose each time (no auto-path)
- Default: your workspace folder

### Making It Automatic (Workarounds)

**Workaround 1: tasks.json startup task**

Add to `.vscode/tasks.json`:
```json
{
  "version": "2.0.0",
  "tasks": [
    {
      "label": "Start Terminal Logging",
      "type": "shell",
      "command": "Start-Transcript -Path '${workspaceFolder}\\terminal_logs\\vscode_${TIMESTAMP}.log'",
      "runOptions": {
        "runOn": "folderOpen"
      },
      "presentation": {
        "reveal": "silent",
        "panel": "shared"
      }
    }
  ]
}
```

Note: `${TIMESTAMP}` doesn't work natively; you'd need a script.

**Workaround 2: Use Profile logging (Option B)**

The PowerShell profile works in VS Code's integrated terminal too!

### Caveats
- No native auto-start for logging
- Input (commands) not captured
- Only works in VS Code
- Must manually start each session

### Verdict
**Use Option B instead** - it works everywhere including VS Code.

---

## Option B: PowerShell Profile Auto-Transcript (RECOMMENDED)

### What It Captures
- All commands you type
- All output (stdout + stderr)
- Prompts and interactive input
- Timestamps
- NOT: Passwords in SecureString prompts (masked)

### How to Enable

**Quick Install (One Command):**
```powershell
# Run from repo root:
.\scripts\install_terminal_logging.ps1
```

**Manual Install:**
```powershell
# 1. Open your profile
notepad $PROFILE

# 2. Add this at the end (or source the file):
. "C:\D\edgedownloads\localrag\repo\scripts\terminal_logging_profile.ps1"

# 3. Restart terminal
```

### How to Stop/Disable

**Temporarily (this session only):**
```powershell
Stop-Transcript
```

**Permanently:**
```powershell
.\scripts\install_terminal_logging.ps1 -Uninstall
```

**Or manually edit profile:**
```powershell
notepad $PROFILE
# Remove or comment out the Terminal Auto-Logging region
```

### How to Find Logs

```powershell
# Show current session's log
Get-TranscriptPath

# List recent logs
Get-RecentLogs

# Open latest log in VS Code
Open-LatestLog

# Manual: Browse to
explorer C:\D\edgedownloads\localrag\terminal_logs
```

### Log File Naming
```
C:\D\edgedownloads\localrag\terminal_logs\
└── 2024-01-15\
    ├── session_093045_MYPC_pwsh.log
    ├── session_143022_MYPC_pwsh.log
    └── session_180512_MYPC_powershell.log
```

Format: `session_HHMMSS_<hostname>_<shell>.log`

### Caveats
- Adds ~50ms to shell startup (negligible)
- Logs accumulate; run cleanup script monthly
- If profile has errors, logging might fail silently
- Some restricted environments block transcripts

---

## Option C: Log Wrapper Script

### What It Captures
- All stdout and stderr from the wrapped command
- Exit code
- Duration
- Command that was run
- Timestamps per line (optional)

### How to Use

```powershell
# Basic usage
.\scripts\log_wrap.ps1 -- .\scripts\run_quick.ps1

# Python command
.\scripts\log_wrap.ps1 -- python -m src.main ingest data\pdfs\test.pdf

# Any command
.\scripts\log_wrap.ps1 -- npm run build

# Quiet mode (less wrapper output)
.\scripts\log_wrap.ps1 -Quiet -- .\scripts\run_full.ps1

# Custom log directory
.\scripts\log_wrap.ps1 -LogDir "C:\logs" -- python script.py
```

### Log File Naming
```
C:\D\edgedownloads\localrag\terminal_logs\
└── 2024-01-15\
    ├── wrap_093045_run_quick.log
    ├── wrap_143022_python.log
    └── wrap_180512_npm.log
```

Format: `wrap_HHMMSS_<command>.log`

### How to Stop/Disable
- Just don't use the wrapper
- It's explicit, not automatic

### Caveats
- Must explicitly wrap each command
- Interactive prompts may behave differently
- Some color codes may not render in logs
- Adds slight overhead (~100ms)

---

## Log Cleanup

### Automatic Cleanup Script

```powershell
# Preview what would be deleted (dry run)
.\scripts\keep_last_30_days.ps1 -WhatIf

# Actually delete old logs
.\scripts\keep_last_30_days.ps1

# Custom retention (keep 7 days)
.\scripts\keep_last_30_days.ps1 -RetentionDays 7

# Custom retention (keep 90 days)
.\scripts\keep_last_30_days.ps1 -RetentionDays 90
```

### Schedule Weekly Cleanup (Task Scheduler)

```powershell
# Create scheduled task (run as admin)
$action = New-ScheduledTaskAction -Execute "pwsh.exe" -Argument "-NoProfile -File C:\D\edgedownloads\localrag\repo\scripts\keep_last_30_days.ps1"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At 3am
Register-ScheduledTask -TaskName "TerminalLogCleanup" -Action $action -Trigger $trigger -Description "Clean old terminal logs"
```

---

## Recommended Setup

For maximum coverage, use **Option B + Option C**:

### Step 1: Install Profile Logging (Option B)
```powershell
cd C:\D\edgedownloads\localrag\repo
.\scripts\install_terminal_logging.ps1
# Restart your terminal
```

This gives you:
- Automatic logging of all terminal sessions
- Works in VS Code, Windows Terminal, plain PowerShell
- Zero effort after setup

### Step 2: Use Wrapper for Critical Scripts (Option C)
```powershell
# For important runs, double-log with wrapper:
.\scripts\log_wrap.ps1 -- .\scripts\run_full.ps1
```

This gives you:
- Clean, isolated log per command
- Easy to find specific run output
- Explicit timestamps per line

### Step 3: Monthly Cleanup
```powershell
# Add to your routine or schedule:
.\scripts\keep_last_30_days.ps1
```

---

## Quick Reference

| Task | Command |
|------|---------|
| Install auto-logging | `.\scripts\install_terminal_logging.ps1` |
| Uninstall auto-logging | `.\scripts\install_terminal_logging.ps1 -Uninstall` |
| Stop this session | `Stop-Transcript` |
| Show current log path | `Get-TranscriptPath` |
| List recent logs | `Get-RecentLogs` |
| Open latest log | `Open-LatestLog` |
| Wrap a command | `.\scripts\log_wrap.ps1 -- <command>` |
| Clean old logs | `.\scripts\keep_last_30_days.ps1` |
| Preview cleanup | `.\scripts\keep_last_30_days.ps1 -WhatIf` |

---

## Troubleshooting

### "Transcript not started" error
- Check if `$PROFILE` exists: `Test-Path $PROFILE`
- Check if logging code is present: `Get-Content $PROFILE`
- Restart terminal after installing

### Logs not appearing
- Check directory exists: `Test-Path C:\D\edgedownloads\localrag\terminal_logs`
- Check permissions on log directory
- Try manual transcript: `Start-Transcript -Path test.log`

### Profile errors on startup
- Edit profile: `notepad $PROFILE`
- Look for syntax errors
- Temporarily disable: rename profile file

### VS Code not logging
- VS Code uses your PowerShell profile if shell is PowerShell
- Verify: `echo $PROFILE` in VS Code terminal
- Restart VS Code after profile changes
