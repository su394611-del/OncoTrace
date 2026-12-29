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
$Dest = Join-Path $Root "models"
$Local = Join-Path $env:TEMP ("medsparse_results_{0}.tgz" -f [guid]::NewGuid().ToString("N").Substring(0,8))
gcloud compute tpus tpu-vm scp "${TpuName}:~/medsparse_results.tgz" -o "IdentitiesOnly=yes" --project=$Project --zone=$Zone
if ($LASTEXITCODE -ne 0) { throw "Results not found yet - is the run finished ([tpu] DONE in run.out)?" }
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
tar -xzf $Local -C $Root
if ($LASTEXITCODE -ne 0) { throw "Extraction failed - aborting, not deleting TPU VM" }

# Verify expected output exists before destroying the only source.
$expected = Join-Path $Dest "eval", "report.md"
$bestDir  = Join-Path $Dest "best"
if (-not (Test-Path -Path $expected)) {
    throw "Missing eval report at $expected - aborting, not deleting TPU VM"
}
if (-not (Test-Path -Path $bestDir)) {
    throw "Missing best/ checkpoint at $bestDir - aborting, not deleting TPU VM"
}
Write-Host "[results] extracted under $Dest (best\ = model to use; eval\report.md = held-out comparison)"
if ($Delete) {
  gcloud compute tpus tpu-vm delete $TpuName --project=$Project --zone=$Zone --quiet
  Write-Host "[tpu] $TpuName deleted"
} else {
  Write-Host "TPU still running (billing continues). Delete with:"
  Write-Host "  gcloud compute tpus tpu-vm delete $TpuName --project=$Project --zone=$Zone"
}
