<#
Download the finished TPU run into MedSparse\models\ and optionally delete the TPU VM.
  .\tpu\fetch_results.ps1 -Zone <zone> [-Delete]
#>
param(
  [string]$Project = $env:GOOGLE_CLOUD_PROJECT,
  [Parameter(Mandatory = $true)][ValidatePattern('^[a-z0-9-]+$')][string]$Zone,
  [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$TpuName = "medsparse-cv",
  [switch]$Delete
)
$ErrorActionPreference = "Stop"
if (-not $Project) { throw "Set your Google Cloud project: pass -Project <id> or set `$env:GOOGLE_CLOUD_PROJECT." }
$Root = Split-Path -Parent $PSScriptRoot
$Local = Join-Path $env:TEMP ("medsparse_results_{0}.tgz" -f [guid]::NewGuid().ToString("N").Substring(0,8))
gcloud compute tpus tpu-vm scp "${TpuName}:~/medsparse_results.tgz" $Local --project=$Project --zone=$Zone
if ($LASTEXITCODE -ne 0) { throw "Results not found yet - is the run finished ([tpu] DONE in run.out)?" }
if (-not (Test-Path -LiteralPath $Local)) { throw "Download reported success but $Local is missing - not deleting TPU VM" }

# Find the run's files from the archive itself, so any run folder name works.
$files = @(tar -tzf $Local)
if ($LASTEXITCODE -ne 0) { throw "The downloaded archive cannot be read - not deleting TPU VM" }
$best = $files | Where-Object { $_ -match '(^|/)best/model\.safetensors$' } | Select-Object -First 1
$report = $files | Where-Object { $_ -match '(^|/)report\.md$' } | Select-Object -First 1
if (-not $best) { throw "No best/model.safetensors in the archive - not deleting TPU VM" }

tar -xzf $Local -C $Root
if ($LASTEXITCODE -ne 0) { throw "Extraction failed - not deleting TPU VM" }

# Verify the files on disk before destroying the only source.
$bestFile = Join-Path $Root $best
if (-not (Test-Path -LiteralPath $bestFile) -or (Get-Item -LiteralPath $bestFile).Length -eq 0) {
  throw "Missing or empty model at $bestFile - not deleting TPU VM"
}
Write-Host "[results] model to use: $(Split-Path -Parent $bestFile)"
if ($report) {
  Write-Host "[results] held-out comparison: $(Join-Path $Root $report)"
} elseif ($TpuName -notlike "*pubmed*") {
  # Only the cancer-vaccine job writes an evaluation report.
  throw "No report.md in the archive - not deleting TPU VM"
}
if ($Delete) {
  gcloud compute tpus tpu-vm delete $TpuName --project=$Project --zone=$Zone --quiet
  Write-Host "[tpu] $TpuName deleted"
} else {
  Write-Host "TPU still running (billing continues). Delete with:"
  Write-Host "  gcloud compute tpus tpu-vm delete $TpuName --project=$Project --zone=$Zone"
}
