<#
.SYNOPSIS
    Guided Windows installer for ShapeForge + ShapeForge Studio Web UI.

.DESCRIPTION
    Creates a self-contained ShapeForge installation (Python 3.14 + virtual
    environment + UI dependencies powered by `uv`) inside a chosen directory
    and writes a double-clickable `Launch-ShapeForge-UI.bat` launcher.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -InstallDir "$HOME\shapeforge-studio"
#>

[CmdletBinding()]
param(
    [string]$InstallDir = "",
    [string]$Source = "",
    [switch]$PyPI,
    [switch]$Upgrade,
    [switch]$Uninstall,
    [switch]$Launch,
    [switch]$Yes
)

$ErrorActionPreference = "Stop"

$DefaultDir = Join-Path $HOME "shapeforge-studio"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CandidateRepo = Split-Path -Parent $ScriptDir

function Write-Info([string]$Msg) {
    Write-Host "[shapeforge-install] $Msg"
}

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    if ($Yes) {
        $InstallDir = $DefaultDir
    } else {
        $PromptVal = Read-Host "Enter installation directory [$DefaultDir]"
        $InstallDir = if ([string]::IsNullOrWhiteSpace($PromptVal)) { $DefaultDir } else { $PromptVal }
    }
}

$InstallDir = [System.IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir))
$MarkerFile = Join-Path $InstallDir ".shapeforge-install"

if ($Uninstall) {
    if (-not (Test-Path $MarkerFile)) {
        throw "Refusing to remove '$InstallDir': '.shapeforge-install' marker not found."
    }
    if (-not $Yes) {
        $Confirm = Read-Host "Remove ShapeForge installation at '$InstallDir'? [y/N]"
        if ($Confirm -notmatch '^[Yy]$') {
            Write-Info "Uninstall cancelled."
            exit 0
        }
    }
    Remove-Item -Recurse -Force $InstallDir
    Write-Info "Removed '$InstallDir'."
    exit 0
}

if ([string]::IsNullOrWhiteSpace($Source)) {
    $PyProjectPath = Join-Path $CandidateRepo "pyproject.toml"
    if (-not $PyPI -and (Test-Path $PyProjectPath) -and ((Get-Content $PyProjectPath -Raw) -match 'name\s*=\s*"shapeforge"')) {
        $Source = "${CandidateRepo}[ui]"
    } else {
        $Source = "shapeforge[ui]"
    }
}

function Ensure-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $candidates = @(
        (Join-Path $HOME ".local\bin\uv.exe"),
        (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe")
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }

    Write-Info "'uv' not found; installing standalone uv binary..."
    Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression

    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "Failed to locate 'uv' after installation."
}

$UvBin = Ensure-Uv
Write-Info "Target directory : $InstallDir"
Write-Info "Package spec     : $Source"
Write-Info "Using uv         : $(& $UvBin --version)"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

& $UvBin python find 3.14 *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Info "Downloading Python 3.14 runtime via uv..."
    & $UvBin python install 3.14
} else {
    Write-Info "Using existing Python 3.14 runtime."
}

$VenvDir = Join-Path $InstallDir ".venv"
if (-not (Test-Path $VenvDir) -or -not $Upgrade) {
    Write-Info "Creating virtual environment at $VenvDir..."
    & $UvBin venv $VenvDir --python 3.14 --clear
}

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$PipArgs = @("pip", "install", "--python", $VenvPy)
if ($Upgrade) { $PipArgs += "--upgrade" }
$PipArgs += $Source

Write-Info "Installing ShapeForge + Web UI dependencies..."
& $UvBin @PipArgs

$PyVer = & $VenvPy -c "import sys; print(sys.version.split()[0])"
@"
install_dir=$InstallDir
package_spec=$Source
python_version=$PyVer
"@ | Set-Content -Encoding UTF8 $MarkerFile

$LauncherBat = Join-Path $InstallDir "Launch-ShapeForge-UI.bat"
@"
@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
"%SCRIPT_DIR%.venv\Scripts\shapeforge-ui.exe" %*
set "RC=%ERRORLEVEL%"
if %RC% neq 0 (
    echo.
    echo ShapeForge UI exited with an error ^(code %RC%^).
    if "%~1"=="" pause
)
exit /b %RC%
"@ | Set-Content -Encoding ASCII $LauncherBat

$CliBat = Join-Path $InstallDir "shapeforge.bat"
@"
@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
"%SCRIPT_DIR%.venv\Scripts\shapeforge.exe" %*
"@ | Set-Content -Encoding ASCII $CliBat

@"
ShapeForge Studio Installation
==============================

Installed in: $InstallDir

1. Double-click or run the Browser UI launcher:
   Launch-ShapeForge-UI.bat

2. Run the ShapeForge CLI:
   shapeforge.bat path\to\config.yaml

3. Uninstall cleanly:
   Delete this directory ($InstallDir).
"@ | Set-Content -Encoding UTF8 (Join-Path $InstallDir "README.txt")

Write-Info "Installation complete!"
Write-Info "Launch ShapeForge Studio by running:"
Write-Info "  $LauncherBat"

if ($Launch) {
    & $LauncherBat
}
