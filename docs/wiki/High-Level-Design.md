# High-Level Design

## Goals and constraints

| Goal | How the design meets it |
|---|---|
| A model that reads oncology and cancer-vaccine literature | Continued pre-training on PubMed with oncology tiers up-weighted, then a cancer-vaccine Q&A curriculum |
| Keep everything learned at each step | Function-preserving architecture upgrades; paper-level held-out split shared by every stage |
| Modern efficiency features at small scale | Grouped-query attention, hybrid sliding-window attention with sinks, fine-grained sparse MoE with a shared expert |
| Train on whatever hardware is available | One code base for CPU, a single consumer or cloud GPU, 1–8 GPUs (DDP) and 8-chip Cloud TPUs (XLA) |
| Honest, reproducible results | Held-out evaluation at every stage, exam benchmarks with chance baselines, run records committed to Git |
| Research use only | Model card and README warnings; no clinical claims |

## System context

```mermaid
flowchart LR
    R(("Researcher"))
    PC["Local PC<br/>Windows, PowerShell<br/>code, data copies, small runs"]
    AWS["AWS us-east-1<br/>g6e.xlarge, 1x NVIDIA L40S<br/>PubMed, SFT, DPO, benchmarks"]
    GCP["Google Cloud<br/>TPU v6e-8 / v5e-8<br/>curriculum SFT"]
    HFD[("Hugging Face datasets<br/>MIRIAD, MedRAG/PubMed,<br/>MedMCQA, PubMedQA, MMLU")]
    HFM[["Hugging Face model repo<br/>medsparse-oncotrace-dpo-v2"]]
    GH[["GitHub<br/>MedSparse OncoTrace code, runs, wiki"]]
    SITE["AI Lab website<br/>su394611-del.github.io"]

    R -- "PowerShell, AWS CLI, gcloud" --> PC
    PC -- "launch, scp code + checkpoints, ssh" --> AWS
    PC -- "launch_tpu.ps1, fetch_results.ps1" --> GCP
    HFD -- "downloaded inside the cloud" --> AWS & GCP
    AWS -- "models, logs, reports (scp)" --> PC
    GCP -- "results tarball" --> PC
    PC -- "upload_folder" --> HFM
    PC -- "git push / PR" --> GH
    HFM & GH --> SITE
```

Large datasets are never uploaded from the PC. Each cloud machine downloads MIRIAD and PubMed itself (incoming
transfer is free, and much faster than an upload from a home connection). Only code and checkpoints of about 150 MB
travel up. Models, logs and reports come back down.

## Components

```mermaid
flowchart TB
    subgraph OPS["Operations (PowerShell / bash)"]
        direction LR
        AWSL["Launch-MedSparse-G6e.ps1<br/>Launch-MedSparse-G6.ps1"]
        TPUL["tpu/launch_tpu.ps1<br/>tpu_vm_run*.sh, fetch_results.ps1"]
        GPUR["pubmed/run_gpu.sh"]
    end
    subgraph DATA["Data preparation"]
        direction LR
        DL["full_sft_miriad.py<br/>download / verify"]
        CB["build_cancer_vaccine_miriad.py<br/>tier classifier + curriculum"]
        PP["pubmed/prepare_pubmed.py<br/>parallel, resumable tokeniser"]
    end
    subgraph TRN["Trainers"]
        direction LR
        SFT["full_sft_miriad.py train<br/>CUDA / CPU SFT"]
        TPU["tpu_train_cancer_vaccine.py<br/>XLA, 8-chip data-parallel"]
        PTR["pubmed/train_pubmed.py<br/>TPU or 1–8 GPUs"]
        RT["router_training.py<br/>router stage, LR groups"]
        DPO["dpo/dpo_medsparse.py<br/>pairs + quality-gated DPO"]
        DPOF["dpo/dpo_medsparse_fixed.py<br/>frozen router, DPOP"]
    end
    subgraph CORE["qa_tester/ — model core"]
        direction LR
        CFG["config.py<br/>ModelConfig"] --> MOD["model.py<br/>MixtralLM, GQAAttention,<br/>SparseMoE, SwiGLUExpert"]
        MOD --> ENG["engine.py<br/>MedicalQAEngine"] --> CLI["__main__.py<br/>download, inspect, ask"]
        MOD --> WRP["medsparse_wrapper.py<br/>GQA / SWA / MoE upcycling"]
    end
    subgraph EV["Evaluation"]
        direction LR
        CVE["cancer_vaccine_eval.py<br/>per-tier ppl, MedMCQA subset"]
        BEN["dpo/bench_medsparse.py<br/>MIRIAD, MedMCQA, PubMedQA, MMLU"]
        GRD["medical_grounded_gpu/<br/>retrieval over reference Q&A"]
    end
    OPS -- "start jobs" --> TRN
    DATA -- "curriculum, tokens" --> TRN
    CORE -- "model + engine" --> TRN
    CORE -- "load checkpoints" --> EV
    TRN -- "checkpoints" --> EV
```

| Component | Responsibility | Key inputs → outputs |
|---|---|---|
| `qa_tester/model.py` | The network: embeddings, 4 blocks of GQA attention + sparse MoE, LM head; KV cache; router bias updates | token ids → logits, aux loss, z-loss, cache |
| `qa_tester/engine.py` | Safe loading (strict key/shape checks, meta-device init), device choice, prompt format, generation | model folder → `GenerationResult` |
| `qa_tester/medsparse_wrapper.py` | Turns a trained v1 checkpoint into the v2 architecture with identical outputs | v1 folder + spec → wrapped folder + `wrapper.json` |
| `build_cancer_vaccine_miriad.py` | Classifies MIRIAD rows into 5 tiers and writes the curriculum, keeping the held-out split | MIRIAD shards → curated Parquet + `subset_manifest.json` |
| `pubmed/prepare_pubmed.py` | Tokenises PubMed into tiered uint16 shards; resumable | JSONL or HF repo → `train/<tier>/*.bin`, `val/<tier>/*.bin`, `manifest.json` |
| `pubmed/train_pubmed.py` | Wraps (once), then continued pre-training with tier sampling, Q&A replay, time-budgeted schedule | tokens + MIRIAD → `best/`, `last/`, `run_summary.json` |
| `full_sft_miriad.py` | Full-parameter SFT with completion-only loss, resumable checkpoints | model + MIRIAD → `step_*/`, `best/` |
| `dpo/dpo_medsparse.py` | Builds chosen/rejected pairs with the model's own samples; DPO with NLL anchor; answer-quality gate | model + curriculum → pairs, `best/`, `dpo_summary.json` |
| `dpo/bench_medsparse.py` | Batched benchmark suite across checkpoints | checkpoints → `report.md`, `results.json`, answers |
| `medical_grounded_gpu/` | Retrieval baseline: matches questions to a curated reference set | question → reference answer + score |

## Deployment view (AWS run)

```mermaid
flowchart TB
    subgraph PCX["Local PC (Windows)"]
        PS["PowerShell + AWS CLI + OpenSSH"]
        LS["Launch-MedSparse-G6e.ps1"]
        EF["Project folder (code)<br/>AWS run folder (models, logs, reports)"]
    end
    subgraph VPC["AWS us-east-1, default VPC"]
        SG{{"Security group medsparse-ssh<br/>port 22 from your IP only"}}
        subgraph EC2["g6e.xlarge: 4 vCPU, 32 GiB, NVIDIA L40S 48 GB"]
            TM["tmux sessions<br/>train / dpo / bench"]
            VENV["/data/venv<br/>PyTorch + CUDA"]
            ROOT[("Root EBS gp3 100 GB<br/>Deep Learning Base AMI")]
            DATA[("/data: EBS gp3 2 TB<br/>code, datasets, models, logs<br/>kept on stop")]
            SCR[("/scratch: local NVMe 250 GB<br/>HF cache; wiped on stop")]
        end
    end
    HF[("Hugging Face Hub")]
    LS -- "run-instances, key pair, SG, user-data mounts disks" --> EC2
    PS -- "ssh / scp" --> SG --> EC2
    HF -- "MIRIAD, PubMed, benchmarks" --> DATA
    TM --> VENV
    TM --> DATA
```

## Key design decisions

| Decision | Alternatives considered | Why |
|---|---|---|
| Upcycle the trained v1 model instead of training v2 from scratch | Train `configs/medsparse_38m_v2.json` from scratch | Keeps everything v1 learned. The upcycled model matches v1 to 1.8e-5 in logits, and perplexity moves only from 12.938 to 12.939 on the 20-question check. |
| Split each expert into 4 sub-experts (16 × 192, top-8, scaling 4) | Copy experts; add new random experts | SwiGLU is a sum over hidden units, so splitting is exact, and fine-grained experts can then specialise. |
| Hybrid attention (layers 0, 2 sliding at 512; layers 1, 3 global) with sinks | All-global; all-sliding | Bounded KV cache on half the layers (2.5 MiB vs 4.0 MiB at 2,048 tokens) while keeping full-context layers. Sinks start at −3, where they're almost neutral. |
| Auxiliary-loss-free balancing bias + z-loss | Large auxiliary loss only | Balances experts through selection only, so the gradient signal stays clean; z-loss keeps router logits small. |
| Router-only warm-up stage | Train everything from step 0 | Upcycled sub-experts start with identical gate rows; the routers must learn to tell them apart first. |
| Sort-based sparse dispatch on GPU; capacity buffers on TPU | Dense evaluation of all experts | Each token only runs through its top-k experts. XLA needs static shapes, so TPU uses fixed per-expert slots. |
| Self-play DPO pairs (reference answer vs own sample) | Human or LLM-judge preferences | Needs no labellers. The limitation, shown by the results, is that it adds little beyond SFT. |
| Checkpoint selection by answer quality for DPO | Lowest DPO loss | DPO loss kept falling while answers got worse in DPO v1; the quality gate prevents that. |
| Native PyTorch + safetensors, not Transformers `AutoModel` | Port to Transformers | Custom architecture; strict loading catches any key or shape mismatch instead of silently using random weights. |
