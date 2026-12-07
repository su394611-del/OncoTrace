<#
Publish docs/wiki/*.md to the GitHub Wiki of this repository.

  powershell -ExecutionPolicy Bypass -File tools\publish_wiki.ps1

First time only: open https://github.com/su394611-del/OncoTrace/wiki, click "Create the first page" and save it
(GitHub creates the wiki's Git repository on that first save). This script then replaces it with the real pages.

Links are converted for the wiki: "Page.md" -> "Page", and "../../path" -> a link to that file on GitHub.
#>
param([string]$Repo = "su394611-del/OncoTrace", [string]$Branch = "main")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$src  = Join-Path $root "docs\wiki"
$tmp  = Join-Path $env:TEMP "oncotrace-wiki"
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }

git clone "https://github.com/$Repo.wiki.git" $tmp
if ($LASTEXITCODE -ne 0) {
    Write-Host "The wiki has no Git repository yet. Open https://github.com/$Repo/wiki, click 'Create the first page', save it, then run this script again." -ForegroundColor Yellow
    exit 1
}

$blob = "https://github.com/$Repo/blob/$Branch/"
$utf8 = New-Object System.Text.UTF8Encoding $false
Get-ChildItem $src -Filter *.md | ForEach-Object {
    $t = [IO.File]::ReadAllText($_.FullName, $utf8)
    $t = [regex]::Replace($t, '\]\(\.\./\.\./([^)]*)\)', { param($m) "](" + $blob + $m.Groups[1].Value + ")" })
    $t = [regex]::Replace($t, '\]\(([A-Za-z0-9_-]+)\.md(#[^)]*)?\)', '](${1}${2})')
    [IO.File]::WriteAllText((Join-Path $tmp $_.Name), $t, $utf8)
    Write-Host "  $($_.Name)"
}

Push-Location $tmp
git add -A
git diff --cached --quiet
if ($LASTEXITCODE -eq 0) { Write-Host "Wiki already up to date." -ForegroundColor Green; Pop-Location; exit 0 }
git commit -q -m "Update wiki from docs/wiki" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push
Pop-Location
Write-Host "Published: https://github.com/$Repo/wiki" -ForegroundColor Green
