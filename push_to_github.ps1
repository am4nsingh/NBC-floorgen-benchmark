# =============================================================
# push_to_github.ps1
# One-shot: init git, commit code, create public GitHub repo,
# and push it. Uses the GitHub CLI (gh).
#
# Prereqs:
#   - Git for Windows installed:        https://git-scm.com/download/win
#   - GitHub CLI installed + signed in: https://cli.github.com/
#       After install, run once:  gh auth login
#
# Run:
#   Right-click this file -> "Run with PowerShell"
#   OR from PowerShell:  .\push_to_github.ps1
# =============================================================

$ErrorActionPreference = "Stop"
$RepoName = "nbc-floorgen-benchmark"
$RepoDesc = "NBC FloorGen: a benchmark for code-compliant floor-plan generation with LLMs."

# Move to the script's folder
Set-Location -Path $PSScriptRoot

Write-Host "==> Working in: $PSScriptRoot" -ForegroundColor Cyan

# 1. Sanity-check tools
foreach ($tool in @("git", "gh")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Error "$tool is not installed or not on PATH. See header of this script for install links."
    }
}

# 2. Confirm gh is authenticated
Write-Host "==> Checking GitHub CLI auth..." -ForegroundColor Cyan
gh auth status 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "You are not signed in to GitHub CLI. Running 'gh auth login' now..." -ForegroundColor Yellow
    gh auth login
    if ($LASTEXITCODE -ne 0) { Write-Error "gh auth login failed." }
}

# 3. Clean up any partial .git directory (Cowork sandbox may have left one)
if (Test-Path ".git") {
    Write-Host "==> Removing partial .git directory left from earlier attempt..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force ".git"
}

# 4. Init repo
Write-Host "==> git init..." -ForegroundColor Cyan
git init -b main | Out-Null
git config user.email "amansingh03245@gmail.com"
git config user.name  "Aman Singh"

# 5. Stage and commit
Write-Host "==> Staging files (respecting .gitignore)..." -ForegroundColor Cyan
git add .
$staged = git diff --cached --name-only | Measure-Object -Line
Write-Host ("    {0} files staged." -f $staged.Lines)

Write-Host "==> Committing..." -ForegroundColor Cyan
git commit -m "Initial commit: NBC FloorGen benchmark code and docs" | Out-Null

# 6. Create the GitHub repo (public) and push
Write-Host "==> Creating public GitHub repo '$RepoName' and pushing..." -ForegroundColor Cyan
gh repo create $RepoName --public --source=. --remote=origin --description $RepoDesc --push

if ($LASTEXITCODE -ne 0) {
    Write-Error "gh repo create failed. If the repo already exists, delete it on GitHub or pick a different name and re-run."
}

# 7. Print URL
$user = gh api user --jq .login
$url  = "https://github.com/$user/$RepoName"
Write-Host ""
Write-Host "==> Done! Your repo is live at:" -ForegroundColor Green
Write-Host "    $url" -ForegroundColor Green
Start-Process $url
