param(
    [ValidateSet('doctor','download','verify','smoke','resume','full','ask')]
    [string]$Mode = 'doctor',
    [string]$Question = 'What is the function of insulin?'
)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Project = Split-Path $Root -Parent
$Python = Join-Path $Project '.venv\Scripts\python.exe'
$Script = Join-Path $Root 'full_sft_miriad.py'
$Data = Join-Path $Project 'datasets\miriad-5.8M'
$Model = Join-Path $Project 'models\medical_sft'
$Out = Join-Path $Project 'models\miriad_full_sft_run1'
if (-not (Test-Path $Python)) { throw "CUDA Python environment missing: $Python" }
if (-not (Test-Path $Script)) { throw "Trainer script missing: $Script" }
Set-Location $Project
switch ($Mode) {
    'doctor' {
        & $Python -c "import torch; print('PyTorch:',torch.__version__); print('CUDA:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
        & $Python -c "import datasets,pyarrow,huggingface_hub,safetensors,tokenizers; print('Dataset dependencies: OK')"
    }
    'download' { & $Python $Script download --data-dir $Data }
    'verify' { & $Python $Script verify --data-dir $Data }
    'smoke' {
        & $Python $Script train --project $Project --model-dir $Model --data-dir $Data `
            --out $Out --device cuda --seq-len 192 --grad-accum 4 --epochs 1 `
            --max-steps 100 --save-every 100 --eval-every 50 --log-every 20
    }
    'resume' {
        $latest = Get-ChildItem -Path $Out -Directory -Filter 'step_*' |
            Where-Object { Test-Path (Join-Path $_.FullName 'optimizer.pt') } |
            Sort-Object Name -Descending | Select-Object -First 1
        if (-not $latest) { throw "No complete checkpoint under $Out. First run -Mode smoke." }
        & $Python $Script train --project $Project --model-dir $Model --data-dir $Data `
            --out $Out --device cuda --seq-len 192 --grad-accum 4 --epochs 1 `
            --max-steps 0 --save-every 2000 --eval-every 500 --log-every 100 `
            --resume $latest.FullName
    }
    'full' {
        & $Python $Script train --project $Project --model-dir $Model --data-dir $Data `
            --out $Out --device cuda --seq-len 192 --grad-accum 4 --epochs 1 `
            --max-steps 0 --save-every 2000 --eval-every 500 --log-every 100
    }
    'ask' {
        $best = Join-Path $Out 'best'
        if (-not (Test-Path (Join-Path $best 'model.safetensors'))) { throw "No best checkpoint at $best" }
        & $Python -m qa_tester ask --model-dir $best --question $Question --device cuda --max-new-tokens 96 --temperature 0
    }
}
if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" }
