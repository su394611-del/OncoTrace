# Infrastructure and Operations

## Where each workload runs

| Workload | Hardware | Why |
|---|---|---|
| Development, unit tests, small evaluations | Local PC (CPU or consumer GPU) | Free; the model has only 40M parameters |
| PubMed pre-training, SFT, DPO, benchmarks | AWS `g6e.xlarge`: 1× NVIDIA L40S (48 GB), 4 vCPU, 32 GiB RAM, 250 GB local NVMe | Fast bf16 training on one GPU, and fits the account's 8-vCPU G-family quota |
| Fallback when no L40S is free | AWS `g6.xlarge`: 1× NVIDIA L4 (24 GB) | Same quota, about 2.3× cheaper per hour, about 2.5× slower |
| Curriculum SFT on 8 chips | Google Cloud TPU v6e-8 or v5litepod-8 | Data-parallel XLA training, about 2–3 hours |

## AWS lifecycle

```mermaid
stateDiagram-v2
    [*] --> Launching: Launch-MedSparse-G6e.ps1
    Launching --> Launching: InsufficientInstanceCapacity → retry zones every 2 min
    Launching --> Running: instance-running, disks mounted
    Running --> Training: ssh → tmux → run stage
    Training --> Running: stage done (logs, best/)
    Running --> Downloading: tar + scp models, logs, reports
    Downloading --> Stopped: stop-instances (keeps /data, wipes /scratch)
    Stopped --> Running: start-instances (new public IP)
    Downloading --> Terminated: terminate-instances
    Terminated --> [*]: delete 2 TB data volume (kept on terminate by design)
```

### 1. Launch (`Launch-MedSparse-G6e.ps1`)

The script runs on the PC in PowerShell with the AWS CLI. In order, it:
1. **Sizes the data disk.** It reads the instance type's EBS limits and either sizes the gp3 data volume to them
   (`$MaxPerf = $true`) or uses the free baseline of 3,000 IOPS and 125 MiB/s (the default, which was enough in
   practice).
2. **Creates SSH access.** It makes the key pair `medsparse-key` (saved to `~\.ssh`) and the security group
   `medsparse-ssh`, which allows port 22 only from your current IP.
3. **Picks the image.** It uses the AWS Deep Learning Base AMI (Ubuntu 22.04, NVIDIA driver + CUDA) through its SSM
   parameter.
4. **Attaches storage.** The root disk is 100 GB gp3. The data disk is 2 TB gp3 with `DeleteOnTermination=false`, and
   it's restored from the newest `MedSparse AWS run backup` snapshot if one exists.
5. **Mounts the disks on every boot,** using a user-data script: `/data` on EBS (formatted only if empty) and
   `/scratch` on the local NVMe, which is wiped whenever the instance stops.

**When no capacity is available,** retry across availability zones, letting AWS pick first:

```powershell
foreach ($az in @("") + $zones) { ...set $Az...; powershell -File .\Launch-try.ps1; if ($LASTEXITCODE -eq 0) { break } }
```

`Launch-MedSparse-G6.ps1` is the same script for the L4.

### 2. Set up and run

```bash
mkdir -p /data/medsparse && cd /data/medsparse && tar -xzf /data/medsparse-run.tgz   # code + checkpoints, scp'd from the PC
python3 -m venv /data/venv && source /data/venv/bin/activate
pip install "torch>=2.6" numpy datasets pyarrow safetensors tokenizers huggingface_hub hf_transfer
tmux new -s train          # every long job runs inside tmux; Ctrl+B then D to detach
set -o pipefail            # so "cmd | tee log && next" stops when cmd fails
```

The datasets are downloaded on the instance from the Hugging Face Hub. Inbound transfer is free and far faster than
uploading the 70 GB PubMed corpus from home.

### 3. Monitor

| Question | Command |
|---|---|
| Is anything running? | `pgrep -af "train_pubmed\|full_sft_miriad\|dpo_medsparse\|bench_medsparse"` |
| Is the GPU busy? | `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader` |
| Progress and ETA | The logs are JSON lines: `step`/`total`/`elapsed_min` (pre-training, DPO), `eta_min` (pair building), `measured_sec_per_step`, `train_tokens_covered` |
| Watch live | `tmux attach -t train` |

### 4. Stop or tear down

```powershell
aws ec2 stop-instances --region us-east-1 --instance-ids <id>             # pause: only storage bills
aws ec2 terminate-instances --region us-east-1 --instance-ids <id>        # removes instance, root disk, NVMe
aws ec2 wait instance-terminated --region us-east-1 --instance-ids <id>
aws ec2 delete-volume --region us-east-1 --volume-id <2 TB data volume>  # it survives termination by design
aws ec2 describe-volumes --region us-east-1 --query "Volumes[].[VolumeId,Size,State]" --output table   # expect empty
```

## Costs (us-east-1, On-Demand, December 2026)

| Item | USD | INR at about ₹96.5/$ (+18% GST if billed in India) |
|---|---|---|
| g6e.xlarge (L40S) | $1.861 / hour | about ₹180 / hour (₹212 with GST) |
| g6.xlarge (L4) | about $0.80 / hour | about ₹77 / hour (₹91 with GST) |
| 2 TB gp3 data volume, baseline performance | about $160 / month | about ₹15,400 / month while it exists, even if stopped |

| Job (L40S) | Time | Approximate cost with GST |
|---|---|---|
| PubMed pre-training (2.1B tokens) | 7.1 h + about 1 h tokenisation | ₹1,700 |
| Curriculum SFT (1 epoch, 605k examples, fp32) | about 36 min | ₹130 |
| DPO v2 (pairs + training + quality gate) | about 40 min | ₹150 |
| Benchmarks (6 checkpoints) | about 25 min | ₹100 |

**Quotas:** the account has 8 On-Demand G-family vCPUs in us-east-1 only, which is enough for two `*.xlarge` GPU
instances. Spot quota is 0. Other regions that sell G6e (Mumbai, Tokyo, Seoul, Osaka, Frankfurt, Stockholm, Ohio,
Oregon) need a quota increase first.

## Cloud TPU (curriculum SFT)

```mermaid
sequenceDiagram
    autonumber
    participant PC as PC (PowerShell)
    participant VM as TPU VM (8 chips)
    participant HF as Hugging Face Hub
    PC->>VM: launch_tpu.ps1 -Zone z -MaxHours 2.5 (uploads code + 150 MB checkpoint)
    VM->>VM: install PyTorch/XLA 2.9
    VM->>HF: download MIRIAD
    VM->>VM: build curriculum, then train 8 replicas (one per chip)
    VM->>VM: evaluate baseline vs trained on CPU, pack medsparse_results.tgz
    PC->>VM: fetch_results.ps1 -Zone z -Delete
    VM-->>PC: results tarball, then the TPU is deleted
```

**How the TPU trainer works:**
- **Static shapes for XLA:** fixed `[32, 256]` batches per chip, dense MoE dispatch, and explicit GQA K/V repeats. A
  test run compiled 6 graphs for 35 executions, so nothing recompiles per step.
- **Time budget:** after warm-up, all chips agree on the slowest step time and fix the total step count to fit
  `-MaxHours`.
- **Early stopping:** after 4 evaluations without improvement on held-out cancer-vaccine and immunology loss, or at
  most 3 curriculum epochs.
- **Curriculum order is kept:** chip *r* takes rows *r*, *r*+8, *r*+16, …, so every epoch ends on the cancer-vaccine
  core.
- **Resume after preemption** with `TRAIN_ARGS="--resume <run>/last"`.
- **Delete the TPU promptly** with `fetch_results.ps1 -Delete`. A TPU that has finished but isn't deleted keeps billing.

## Lessons from the AWS run

| Issue | Fix now in place |
|---|---|
| `best/` saved at SFT step 1 because only 64 validation examples were used | Use a larger `--eval-samples` and check `trainer_state.json` before using `best/` |
| DPO v1 learned to stop ending its answers | `<eos>` is never scored in rejected answers, truncated rejected answers are dropped, and the checkpoint is selected by answer quality |
| The curriculum repeats core tiers, giving duplicate DPO prompts | DPO de-duplicates by `qa_id` |
| A few MIRIAD texts crash the tokenizer (`<unk>` missing from the vocabulary) | Pair building, training and benchmarks skip those texts and count them |
| `cmd \| tee log && next` ran `next` even when `cmd` failed | `set -o pipefail` before chained runs |
| L40S capacity in one zone ran out | The zone-retry loop; let AWS pick the zone first |
| The 2 TB volume survived `terminate` and kept billing | Delete it explicitly, or snapshot only the used space |
