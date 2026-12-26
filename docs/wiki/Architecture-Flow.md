# Architecture Flow

How data becomes a released model: the sources, each processing and training stage, the checkpoints they produce, and
the evaluation gates in between.

## End-to-end flow

```mermaid
flowchart TB
    subgraph SRC["Data sources (Hugging Face Hub)"]
        MIRIAD[("MIRIAD 5.8M<br/>medical Q&A grounded in papers<br/>64 Parquet shards, 7.6 GB")]
        PUBMED[("MedRAG/PubMed<br/>23.9M abstracts<br/>1,166 JSONL files, 70 GB")]
    end

    subgraph PREP["Data preparation"]
        SPLIT["Paper-level split<br/>seed 42, 2% of papers held out"]
        CUR["Cancer-vaccine curriculum<br/>build_cancer_vaccine_miriad.py<br/>5 tiers, about 617k rows"]
        TOK["PubMed tokenisation<br/>prepare_pubmed.py<br/>uint16 shards per tier, 0.5% PMIDs held out"]
    end

    subgraph TRAIN["Training stages (all full-parameter, no LoRA)"]
        S1["1. MIRIAD SFT<br/>full_sft_miriad.py<br/>v1, 38.8M params"]
        S2["2. Upcycle architecture<br/>medsparse_wrapper.py<br/>GQA + hybrid SWA + 16-expert MoE<br/>function-preserving"]
        S3["3. PubMed continued pre-training<br/>train_pubmed.py<br/>tier-weighted + MIRIAD Q&A replay"]
        S4["4. Curriculum SFT<br/>full_sft_miriad.py"]
        S5["5. DPO<br/>dpo_medsparse.py<br/>build-pairs → train"]
    end

    subgraph EVAL["Evaluation gates"]
        E1["Held-out MIRIAD<br/>perplexity, F1, ROUGE-L,<br/>EOS rate, repetition"]
        E2["Exams<br/>MedMCQA, PubMedQA, MMLU-medical"]
    end

    subgraph OUT["Release"]
        HF[["Hugging Face model repo<br/>weights + medsparse/ code + card"]]
        GH[["GitHub MedSparse OncoTrace<br/>code + run records + wiki"]]
    end

    MIRIAD --> SPLIT --> S1
    SPLIT --> CUR
    PUBMED --> TOK
    S1 --> S2 --> S3
    TOK --> S3
    CUR -. "Q&A replay" .-> S3
    S3 --> S4
    CUR --> S4
    S3 -- "DPO v2 start" --> S5
    S4 -. "DPO v1 start" .-> S5
    CUR --> S5
    S3 & S4 & S5 --> E1 & E2
    E1 -- "best checkpoint" --> HF
    E1 & E2 --> GH
```

**Rules that hold across every stage:**
- **No paper leaks into training.** The same paper-level validation split (seed 42, 2%) is used for SFT, Q&A replay
  during PubMed training, DPO pair building and evaluation.
- **Every stage is full-parameter.** There are no adapters or LoRA modules, and nothing is frozen except during the
  first 500 PubMed steps, when only the routers learn (see [Training Pipeline](Training-Pipeline.md)).
- **Stages hand over standard checkpoints.** Each saves `model.safetensors` + `config.json`/`model_config.json` +
  `tokenizer.json`, which every later stage, the evaluators and `qa_tester` load directly.

## Checkpoint lineage (AWS run, 6–7 December 2026)

```mermaid
flowchart LR
    V1["v1 MIRIAD SFT<br/>38.78M<br/>MIRIAD ppl 11.53"]
    W["Upcycled init<br/>40.57M<br/>max logit diff 1.8e-5"]
    PT["PubMed pre-trained<br/>142,513 steps, 2.10B tokens<br/>MIRIAD ppl 9.10"]
    SB["SFT 'best' = step 1<br/>ppl 9.10"]
    SF["SFT final, step 18,896<br/>ppl 10.26, F1 0.361"]
    D1["DPO v1<br/>ppl 12.30, F1 0.272<br/>answers stop 62%"]
    D2["DPO v2, released<br/>ppl 9.28, F1 0.353<br/>repetition -14%"]

    V1 --> W --> PT --> SB --> D1
    PT --> SF
    PT --> D2

    classDef good fill:#d9f2d9,stroke:#2e7d32,color:#111
    classDef bad fill:#f9d6d5,stroke:#c62828,color:#111
    classDef warn fill:#fff1c2,stroke:#b38600,color:#111
    class D2,PT good
    class D1 bad
    class SB warn
```

**Reading the lineage:**
- **SFT `best` is effectively the PubMed model.** The SFT script chose `best` on only 64 held-out examples, and no
  later step beat step 1, so DPO v1 started from an almost untouched checkpoint.
- **DPO v1 degraded the model.** It penalised `<eos>` in rejected answers and picked its checkpoint by DPO loss, so
  answers stopped ending (62%) and the reference answers became less likely.
- **DPO v2 is the released model.** It starts from the PubMed checkpoint, never penalises `<eos>`, anchors to the
  reference answers with an NLL term, and keeps a checkpoint only if answer quality improves without more
  repetition or fewer finished answers.

## Request flow at inference

```mermaid
sequenceDiagram
    autonumber
    participant U as User / script
    participant E as MedicalQAEngine
    participant T as Tokenizer (BPE, 30,001)
    participant M as MixtralLM

    U->>E: answer(question, max_new_tokens, temperature)
    E->>E: build prompt: ### System / ### User / ### Assistant
    E->>T: encode(prompt)
    T-->>E: token ids
    loop prefill in chunks of 128 tokens
        E->>M: forward(chunk, offset, past_key_values, use_cache=True)
        M-->>E: logits + KV cache (rolling 511 on sliding layers, full on global)
    end
    loop until <eos> or max_new_tokens
        E->>E: greedy, or temperature + top-k + top-p sampling
        E->>M: forward(next token, offset, cache)
        M-->>E: next logits + updated cache
    end
    E->>T: decode(generated ids)
    E-->>U: GenerationResult(answer, tokens, tokens/s, stop_reason)
```
