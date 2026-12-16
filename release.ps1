<#
.SYNOPSIS
  Bump version, build UTWO UVR Studio + installer, and publish a GitHub Release
  so installed apps automatically download and offer to update.

.EXAMPLES
  powershell -ExecutionPolicy Bypass -File release.ps1 -Bump patch -Notes "- Improved auto-updater"
  powershell -ExecutionPolicy Bypass -File release.ps1 -Version 0.2.0
  powershell -ExecutionPolicy Bypass -File release.ps1 -Bump patch -Draft
  powershell -ExecutionPolicy Bypass -File release.ps1 -Bump patch -DryRun
#>
param(
    [string]$Version,
    [ValidateSet("patch", "minor", "major")]
    [string]$Bump,
    [string]$Notes,
    [string]$NotesFile,
    [switch]$Draft,
    [switch]$CommitAll,
    [switch]$NoCommit,
    [switch]$SkipBuild,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$repo = "ArmZOfficial/UVR-STUDIO"

$tauriConfPath = Join-Path $root "src-tauri\tauri.conf.json"
$appCargoPath = Join-Path $root "src-tauri\Cargo.toml"
$setupCargoPath = Join-Path $root "installer\Cargo.toml"

function Write-Utf8NoBom([string]$Path, [string]$Content) {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $utf8)
}

function Set-PackageVersion([string]$Path, [string]$NewVer) {
    $raw = [System.IO.File]::ReadAllText($Path)
    if ($Path.EndsWith(".json")) {
        $updated = [regex]::Replace($raw, '("version"\s*:\s*")[^"]+(")', "`${1}$NewVer`${2}", 1)
    } else {
        $updated = [regex]::Replace($raw, '(?m)^(version\s*=\s*")[^"]+(")', "`${1}$NewVer`${2}", 1)
    }
    if ($updated -eq $raw) {
        Write-Host "  (already $NewVer) $Path" -ForegroundColor DarkGray
    } else {
        Write-Utf8NoBom $Path $updated
        Write-Host "  updated -> $NewVer : $Path" -ForegroundColor Cyan
    }
}

# 1. Resolve current & target version
$currentVer = (Get-Content $tauriConfPath -Raw | ConvertFrom-Json).version
if (-not $Version -and -not $Bump) {
    Write-Host "Current version: $currentVer" -ForegroundColor White
    Write-Host ""
    Write-Host "Usage:" -ForegroundColor Yellow
    Write-Host "  .\release.ps1 -Bump patch [-Notes '...']"
    Write-Host "  .\release.ps1 -Version 0.2.0 [-NotesFile notes.md]"
    Write-Host "  Flags: -Draft  -NoCommit  -SkipBuild  -DryRun"
    exit 1
}

if (-not $Version) {
    $parts = $currentVer.Split('.') | ForEach-Object { [int]$_ }
    switch ($Bump) {
        "major" { $Version = "$($parts[0] + 1).0.0" }
        "minor" { $Version = "$($parts[0]).$($parts[1] + 1).0" }
        "patch" { $Version = "$($parts[0]).$($parts[1]).$($parts[2] + 1)" }
    }
}

$Version = $Version.TrimStart('v', 'V')
if ($Version -notmatch '^\d+\.\d+\.\d+$') {
    throw "Invalid semver version '$Version'. Expected format: X.Y.Z (e.g. 0.1.10)"
}

$tag = "v$Version"
$installerPath = Join-Path $root "dist\UTWO-UVR-Studio-Setup-$Version.exe"

Write-Host "==> Release plan: $currentVer -> $Version ($tag)" -ForegroundColor White
Write-Host "    Repository : $repo"
Write-Host "    Installer  : $installerPath"
if ($Draft) { Write-Host "    Mode       : DRAFT release" -ForegroundColor Yellow }

# 2. Pre-flight check for GitHub CLI
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw "GitHub CLI ('gh') not found on PATH. Install from https://cli.github.com/"
}
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& gh auth status *> $null
$ghAuthRc = $LASTEXITCODE
& gh release view $tag -R $repo *> $null
$ghReleaseRc = $LASTEXITCODE
$ErrorActionPreference = $prevEap

if ($ghAuthRc -ne 0) {
    throw "GitHub CLI is not authenticated. Run 'gh auth login' first."
}
if ($ghReleaseRc -eq 0) {
    throw "Release $tag already exists on $repo. Pick a newer version."
}

if ($DryRun) {
    Write-Host "==> DryRun complete. No files were changed and nothing was published." -ForegroundColor Green
    exit 0
}

# 3. Sync version across tauri.conf.json, src-tauri/Cargo.toml, installer/Cargo.toml
Write-Host "==> Syncing version to $Version" -ForegroundColor White
Set-PackageVersion $tauriConfPath $Version
Set-PackageVersion $appCargoPath $Version
Set-PackageVersion $setupCargoPath $Version

# 4. Build app + installer
if (-not $SkipBuild) {
    Write-Host "==> Running build-setup.ps1" -ForegroundColor White
    & powershell -ExecutionPolicy Bypass -File (Join-Path $root "build-setup.ps1")
    if ($LASTEXITCODE -ne 0) {
        throw "build-setup.ps1 failed"
    }
}

if (-not (Test-Path $installerPath)) {
    throw "Expected installer not found: $installerPath"
}

$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $installerPath).Hash.ToLower()
$mb = [math]::Round((Get-Item $installerPath).Length / 1MB, 1)
Write-Host "==> Artifact ready: $installerPath ($mb MB)" -ForegroundColor Green
Write-Host "    SHA-256: $hash" -ForegroundColor DarkGray

# 5. Commit & push tag (unless -NoCommit)
if (-not $NoCommit) {
    Write-Host "==> Committing version bump and pushing tag $tag" -ForegroundColor White
    $gitSafe = @("-c", "safe.directory=*")
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    if ($CommitAll) {
        & git @gitSafe add -A *> $null
    } else {
        & git @gitSafe add -- "src-tauri/tauri.conf.json" "src-tauri/Cargo.toml" "installer/Cargo.toml" "src-tauri/Cargo.lock" "installer/Cargo.lock" *> $null
    }
    $staged = & git @gitSafe diff --cached --name-only
    $ErrorActionPreference = $prevEap
    if ($staged) {
        $commitMsg = if ($CommitAll -and $Notes) { "release $tag`: $Notes" } else { "chore: release $tag" }
        & git @gitSafe commit -m $commitMsg
        if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & git @gitSafe push origin HEAD
    $pushRc = $LASTEXITCODE
    if ($pushRc -eq 0) {
        & git @gitSafe tag -f $tag
        & git @gitSafe push origin $tag --force
        $pushRc = $LASTEXITCODE
    }
    $ErrorActionPreference = $prevEap
    if ($pushRc -ne 0) { throw "git push failed" }
}

# 6. Publish GitHub Release
Write-Host "==> Publishing GitHub Release $tag" -ForegroundColor White
$ghArgs = @(
    "release", "create", $tag, $installerPath,
    "--repo", $repo,
    "--title", "UTWO UVR Studio $Version"
)
if ($Draft) {
    $ghArgs += "--draft"
}
if ($NotesFile) {
    $ghArgs += @("--notes-file", $NotesFile)
} elseif ($Notes) {
    $ghArgs += @("--notes", $Notes)
} else {
    $ghArgs += "--generate-notes"
}

& gh @ghArgs
if ($LASTEXITCODE -ne 0) {
    throw "gh release create failed"
}

Write-Host ""
Write-Host "==> Published $tag! Installed copies of UTWO UVR Studio will auto-download this update." -ForegroundColor Green
