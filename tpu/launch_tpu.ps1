<#
Launch MedSparse full-parameter training on a Cloud TPU v6e-8 or v5e-8 (8 chips, one VM, 8 data-parallel replicas).
  -Job cancer-vaccine  MIRIAD cancer-vaccine SFT of the wrapped model (default)
  -Job pubmed          continued pre-training on MedRAG/PubMed (70 GB, downloaded and tokenised on the VM;
                       nothing large is uploaded from the laptop: only code + the 38.8M MIRIAD checkpoint)
Run from anywhere on the laptop; paths are relative to this script (Healthcare_MoE_QA_Tester\tpu).

Prerequisite (once): build the wrapped model
  python -m qa_tester.medsparse_wrapper build --src hf_release\medsparse-healthcare-miriad-sft --out models\medsparse_miriad_gqa_swa_moe

Examples
  .\tpu\launch_tpu.ps1 -Zone <your v6e zone> -MaxHours 2.5
  .\tpu\launch_tpu.ps1 -Accelerator v5litepod-8 -Zone <your v5e zone> -MaxHours 3
  .\tpu\launch_tpu.ps1 -Job pubmed -Zone <your v6e zone> -MaxHours 2.5
Then: .\tpu\fetch_results.ps1 -Zone <same zone>   (add -Delete to remove the TPU afterwards)
#>
param(
  [string]$Project = $env:GOOGLE_CLOUD_PROJECT,
  [Parameter(Mandatory = $true)][string]$Zone,
  [ValidateSet("v6e-8", "v5litepod-8")][string]$Accelerator = "v6e-8",
  [ValidateSet("cancer-vaccine", "pubmed")][string]$Job = "cancer-vaccine",
  [string]$TpuName = "",
  [double]$MaxHours = 2.5,
  [string]$Bucket = "",
  [switch]$Spot
)
$ErrorActionPreference = "Stop"
if (-not $Project) { throw "Set your Google Cloud project: pass -Project <id> or set `$env:GOOGLE_CLOUD_PROJECT." }
$Runtime = if ($Accelerator -eq "v6e-8") { "v2-alpha-tpuv6e" } else { "v2-alpha-tpuv5-lite" }
$Root = Split-Path -Parent $PSScriptRoot
if (-not $TpuName) { $TpuName = if ($Job -eq "pubmed") { "medsparse-pubmed" } else { "medsparse-cv" } }
if ($Job -eq "pubmed") {
  $Model = Join-Path $Root "hf_release\medsparse-healthcare-miriad-sft"     # wrapped on the VM (exact)
  $ModelName = "medsparse-healthcare-miriad-sft"
  $VmScript = "tpu/tpu_vm_run_pubmed.sh"
} else {
  $Model = Join-Path $Root "models\medsparse_miriad_gqa_swa_moe"
  $ModelName = "medsparse_miriad_gqa_swa_moe"
  $VmScript = "tpu/tpu_vm_run.sh"
}
if (-not (Test-Path (Join-Path $Model "model.safetensors"))) {
  throw "Model not found at $Model. (cancer-vaccine: build the wrapped model first, see the header)"
}

# 1. Package code + wrapped model (~150 MB); MIRIAD itself is downloaded on the VM.
$Stage = Join-Path $env:TEMP "medsparse_tpu"
Remove-Item -Recurse -Force $Stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force (Join-Path $Stage "MIRIAD_5_8M_Full_Parameter_SFT"), (Join-Path $Stage "models"), (Join-Path $Stage "pubmed") | Out-Null
Copy-Item -Recurse (Join-Path $Root "qa_tester") (Join-Path $Stage "qa_tester")
Copy-Item (Join-Path $Root "MIRIAD_5_8M_Full_Parameter_SFT\*.py") (Join-Path $Stage "MIRIAD_5_8M_Full_Parameter_SFT")
Copy-Item (Join-Path $Root "pubmed\*.py") (Join-Path $Stage "pubmed")
Copy-Item (Join-Path $Root "pubmed\*.sh") (Join-Path $Stage "pubmed")
Copy-Item -Recurse (Join-Path $Root "tpu") (Join-Path $Stage "tpu")
Copy-Item -Recurse $Model (Join-Path $Stage "models\$ModelName")
Get-ChildItem -Recurse -Directory $Stage -Filter "__pycache__" | Remove-Item -Recurse -Force
$Tgz = Join-Path $env:TEMP "medsparse_tpu.tgz"
Remove-Item $Tgz -ErrorAction SilentlyContinue
tar -C $Stage -czf $Tgz .
Write-Host "[package] $Tgz ($([math]::Round((Get-Item $Tgz).Length / 1MB)) MB)"

# 2. Create the TPU VM (8 chips on one host).
$create = @("compute", "tpus", "tpu-vm", "create", $TpuName, "--project=$Project", "--zone=$Zone",
            "--accelerator-type=$Accelerator", "--version=$Runtime")
if ($Spot) { $create += "--spot" }
gcloud @create
if ($LASTEXITCODE -ne 0) { throw "TPU creation failed (quota/zone?)" }

# 3. Upload and start in the background (survives disconnects).
gcloud compute tpus tpu-vm scp $Tgz "${TpuName}:~/medsparse_tpu.tgz" --project=$Project --zone=$Zone
$remote = "rm -rf ~/medsparse && mkdir -p ~/medsparse && tar -xzf ~/medsparse_tpu.tgz -C ~/medsparse && " +
          "cd ~/medsparse && nohup bash $VmScript $MaxHours $Bucket > ~/medsparse/run.out 2>&1 < /dev/null &"
gcloud compute tpus tpu-vm ssh $TpuName --project=$Project --zone=$Zone --command=$remote

Write-Host ""
Write-Host "Started $Job on $Accelerator ($Zone). Follow progress:"
Write-Host "  gcloud compute tpus tpu-vm ssh $TpuName --project=$Project --zone=$Zone --command='tail -f ~/medsparse/run.out'"
Write-Host "When the log shows [tpu] DONE:  .\tpu\fetch_results.ps1 -Zone $Zone -TpuName $TpuName   (add -Delete to stop billing)"
