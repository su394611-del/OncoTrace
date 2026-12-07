# Low-Level Design

Internals of the MedSparse model (`qa_tester/`), the upcycling transforms, the trainers' core loops and the file
formats. Figures refer to the released configuration unless stated.

## 1. Configuration (`qa_tester/config.py` → `config.json`)

| Field | Released value | Meaning |
|---|---|---|
| `vocab_size`, `hidden_size`, `num_layers` | 30,001 / 384 / 4 | BPE vocabulary, residual width, decoder blocks |
| `num_heads`, `num_kv_heads`, `head_dim` | 6 / 2 / `null` (= 64) | Grouped-query attention: 3 query heads share each KV head |
| `attention_mode`, `global_every`, `sliding_window` | `hybrid` / 2 / 512 | Layers 0, 2 sliding; layers 1, 3 global |
| `attention_sinks`, `attention_chunk` | `true` / 128 | One learned sink logit per head; query-chunk size for masked attention |
| `rope_theta`, `rope_local_theta`, `max_seq_len` | 1e6 / `null` / 4,096 | One RoPE base on every layer (kept from v1) |
| `num_experts`, `intermediate_size`, `top_k` | 16 / 192 / 8 | Fine-grained routed SwiGLU experts |
| `num_shared_experts`, `shared_intermediate_size` | 1 / 384 | Always-on shared expert |
| `router`, `routed_scaling_factor` | `softmax` / 4.0 | Gate type; multiplier on normalised top-k weights |
| `router_bias_update_rate`, `router_z_loss_coef`, `aux_loss_coef` | 1e-3 / 1e-3 / 0.02 | Aux-free balancing bias step, z-loss weight, Switch aux loss weight |
| `moe_dispatch`, `moe_capacity_factor` | `sparse` / 1.5 | `sparse` (GPU/CPU), `capacity` (TPU), `dense` (tests) |
| `qk_norm`, `tie_embeddings`, `gradient_checkpointing` | `false` / `false` / `false` | Off in the released model |

## 2. Class structure

```mermaid
classDiagram
    direction LR
    class ModelConfig {
        +int vocab_size, hidden_size, num_layers
        +int num_heads, num_kv_heads
        +str attention_mode
        +int sliding_window, global_every
        +bool attention_sinks
        +int num_experts, top_k, num_shared_experts
        +float routed_scaling_factor
        +float router_bias_update_rate
        +str moe_dispatch
        +layer_is_sliding(i) bool
        +layer_rope_theta(i) float
        +from_json(path) ModelConfig
    }
    class MixtralLM {
        +Embedding embed
        +ModuleList~TransformerBlock~ layers
        +RMSNorm norm
        +Linear lm_head
        +forward(input_ids, labels, offset, past_key_values, use_cache) dict
        +update_router_biases(reduce_fn)
        +layer_types() list
    }
    class TransformerBlock {
        +RMSNorm attn_norm, ffn_norm
        +GQAAttention attn
        +SparseMoE moe
        +forward(x, offset, past, use_cache)
    }
    class GQAAttention {
        +Linear q_proj, k_proj, v_proj, o_proj
        +Parameter sinks [heads]
        +bool is_sliding
        +int window
        +forward(x, offset, past, use_cache) (out, cache)
    }
    class SparseMoE {
        +Linear gate [hidden to experts]
        +ModuleList~SwiGLUExpert~ experts
        +SwiGLUExpert shared_expert
        +buffer expert_bias [experts]
        +forward(x) (out, aux, z)
        +update_bias(reduce_fn)
    }
    class SwiGLUExpert {
        +Linear w1, w3 [hidden to inner]
        +Linear w2 [inner to hidden]
        +forward(x) = w2(silu(w1 x) * w3 x)
    }
    class RMSNorm
    class MedicalQAEngine {
        +MixtralLM model
        +Tokenizer tokenizer
        +from_directory(dir, device) MedicalQAEngine
        +build_prompt(question) str
        +answer(question, max_new_tokens, temperature, top_k, top_p) GenerationResult
    }
    class MedSparseGQASlidingMoEWrapper {
        +from_pretrained(src, gqa, sliding, moe)
        +from_spec(src, spec)
        +save_pretrained(out)
        +update_router_biases()
    }
    MixtralLM *-- "4" TransformerBlock
    MixtralLM *-- RMSNorm
    TransformerBlock *-- GQAAttention
    TransformerBlock *-- SparseMoE
    TransformerBlock *-- "2" RMSNorm
    SparseMoE *-- "16 routed + 1 shared" SwiGLUExpert
    MixtralLM --> ModelConfig
    MedicalQAEngine o-- MixtralLM
    MedSparseGQASlidingMoEWrapper o-- MixtralLM
```

## 3. Forward pass

```mermaid
flowchart TB
    IN["input_ids [B, T]"] --> EMB["embed → x [B, T, 384]"]
    EMB --> L0
    subgraph BLOCK["TransformerBlock (×4; layers 0, 2 sliding · 1, 3 global)"]
        L0["x"] --> N1["RMSNorm"] --> ATT["GQAAttention<br/>RoPE θ=1e6 · 6 Q / 2 KV heads<br/>sinks · window 512 on sliding layers"]
        ATT --> ADD1(("+"))
        L0 --> ADD1
        ADD1 --> N2["RMSNorm"] --> MOE["SparseMoE<br/>16 routed experts, top-8, ×4<br/>+ shared expert"]
        MOE --> ADD2(("+"))
        ADD1 --> ADD2
    end
    ADD2 --> FN["final RMSNorm"] --> HEAD["lm_head → logits [B, T, 30001]"]
    MOE -. "aux, z per layer (averaged)" .-> LOSS
    HEAD --> LOSS["loss = CE(labels, ignore -100)<br/>+ 0.02 · aux + 0.001 · z"]
```

Each block is pre-norm with residual connections. The returned dictionary holds `logits`, `loss`, `ce_loss`,
`aux_loss`, `router_z_loss` and, with `use_cache=True`, `past_key_values`.

## 4. Attention

`GQAAttention.forward` projects Q (6 heads) and K/V (2 heads, head size 64), applies RoPE at absolute positions
`offset … offset+T−1`, appends any cached K/V, and then takes one of three paths:

```mermaid
flowchart TB
    A["q, k, v after RoPE<br/>(+ cached k, v if past)"] --> D1{"past is None<br/>and no sinks<br/>and T ≤ window?"}
    D1 -- yes --> FAST["Fast path<br/>SDPA is_causal=True<br/>native enable_gqa (FlashAttention-capable)"]
    D1 -- no --> D2{"past given?<br/>(decoding)"}
    D2 -- yes --> CACHED["Cached path<br/>_attend(q, k, v, qpos, kpos, window, sinks)<br/>absolute-position mask"]
    D2 -- no --> CHUNK["Chunked path<br/>query chunks of 128;<br/>keys from max(0, qs − window + 1)<br/>O(T · (window + chunk)) on sliding layers"]
    FAST & CACHED & CHUNK --> O["o_proj → [B, T, 384]"]
    O --> C{"use_cache?"}
    C -- "sliding layer" --> R["keep last window − 1 = 511 K/V"]
    C -- "global layer" --> F["keep all K/V"]
```

**Mask.** A key at position `j` is allowed for a query at position `i` when `j ≤ i` (causal) and, on sliding
layers, `i − j < 512`.

**Attention sinks.** Each head has one learned scalar `s_h`. `_attend` appends a virtual key with K = 0 and V = 0
whose attention logit is `s_h`. It adds `exp(s_h)` to the softmax denominator and nothing to the output, so a head can
"attend to nothing" instead of being forced onto real tokens. The wrapper initialises sinks at −3, where their effect
is almost zero.

**GQA on TPU.** XLA's SDPA lowering has no `enable_gqa`, so on `xla` devices K and V are repeated
`num_heads / num_kv_heads = 3` times explicitly.

**KV cache size.** At 2,048 tokens in fp16: 4.0 MiB for v1 (all-global) and 2.5 MiB for the released hybrid model.

## 5. Sparse MoE

```mermaid
flowchart TB
    X["tokens x [N, 384]"] --> G["gate: logits [N, 16] (fp32)"]
    G --> P["affinity = softmax(logits)"]
    P --> S["select = affinity + expert_bias"]
    S --> K["top-8 indices per token"]
    P --> W["weights = affinity at those indices<br/>÷ their sum × 4 (routed_scaling_factor)"]
    K & W --> DSP{"moe_dispatch"}
    DSP -- "sparse (GPU/CPU)" --> SP["argsort expert ids (stable)<br/>bincount per expert<br/>run each expert on its contiguous slice<br/>index_add weighted outputs back"]
    DSP -- "capacity (TPU)" --> CP["cap = ceil(1.5 · N · 8 / 16) slots per expert<br/>slot = arrival order; overflow → dummy row (dropped, logged as drop_frac)<br/>batched bmm over stacked expert weights"]
    DSP -- "dense (tests)" --> DN["every expert on every token,<br/>weighted by gates (0 if not selected)"]
    SP & CP & DN --> SUM(("+"))
    X --> SH["shared expert (width 384)"] --> SUM
    SUM --> OUT["output [N, 384]"]
    G --> Z["z = mean(logsumexp(logits)²)"]
    P & K --> AUX["aux = 16 · Σ_e mean_prob_e · token_fraction_e"]
```

**Balancing.** The `expert_bias` buffer only changes **which** experts are selected; the mixing weights still come
from the un-biased softmax. During training each layer accumulates per-expert token counts. After every
`optimizer.step()`, trainers call `model.update_router_biases()`, which all-reduces the counts across replicas and
applies `bias += 0.001 · sign(mean_load − load)`. Under-used experts move up and over-used experts move down.

**Why `sparse` is a loop.** The per-expert slices have data-dependent sizes. That's efficient on GPU but would make XLA
recompile every step, which is why TPU uses `capacity` (static shapes; identical to `sparse` when nothing overflows).

## 6. Function-preserving upcycling (`qa_tester/medsparse_wrapper.py`)

```mermaid
flowchart LR
    subgraph V1["v1 layer (38.78M model)"]
        G1["gate [4 × 384]"]
        E1["4 experts × 768, top-2"]
    end
    subgraph T["Transforms"]
        TG["apply_gqa<br/>keep 2 KV heads → exact"]
        TS["apply_sliding_window<br/>hybrid, window 512, global_every 2<br/>sinks = −3"]
        TM["apply_moe (granularity 4)<br/>split w1/w3 rows and w2 columns into 4 × 192<br/>repeat each gate row 4×<br/>top_k 2 → 8, scaling ×4<br/>shared expert: w2 = 0<br/>expert_bias = 0"]
    end
    subgraph V2["v2 layer (40.57M model)"]
        G2["gate [16 × 384]"]
        E2["16 experts × 192, top-8<br/>+ shared expert 384"]
    end
    V1 --> TG --> TS --> TM --> V2
```

**Why the output doesn't change:**
- **Probabilities split evenly.** Repeating a gate row 4 times turns each original probability `p` into four
  sub-expert probabilities of `p/4`.
- **The same experts are chosen.** Top-8 selects all four copies of each of the original top-2 experts.
- **The weights come back.** Normalising gives `p/(4·(p_a + p_b))` per sub-expert, and the ×4 scaling restores
  `p/(p_a + p_b)`, the original weight.
- **The outputs add up.** SwiGLU sums over its hidden units, so the 4 sub-experts' outputs add up to the original
  expert's output.
- **The new parts start silent.** The shared expert's output projection is zero, so it adds nothing. A sink logit of
  −3 contributes about e⁻³ to a softmax denominator that already contains all real keys.

**Measured on the real checkpoint:**
- **Largest logit difference:** 1.8e-5.
- **Answer perplexity** on the 20-question check: 12.938 before, 12.939 after.

Every transform returns a new config and state dict, and the wrapped folder records its spec in `wrapper.json`.

## 7. Training loops

### SFT (`full_sft_miriad.py`): sequence format

```
<bos>? ### System:\nProvide accurate educational medical information, and acknowledge uncertainty.\n\n### User:\n{question}\n\n### Assistant:\n{answer}<eos>
```

**How a sequence is built:**
- **Labels:** only the answer tokens and `<eos>` are supervised. Every prompt token gets label −100.
- **Long sequences:** if a sequence is longer than `--seq-len`, the prompt keeps up to half the window and the answer
  is truncated, but `<eos>` is always kept.
- **Batches:** micro-batch `--batch-size` × `--grad-accum`, AdamW, warm-up then constant LR.
- **Bias updates:** after each step, `update_router_biases()`.
- **Checkpoints:** `step_*/` holds the model plus `optimizer.pt` for resuming (the last 2 are kept). `best/` has the
  lowest completion cross-entropy on the held-out sample.

### PubMed continued pre-training (`pubmed/train_pubmed.py`)

```mermaid
flowchart TB
    W["--wrap-from v1 folder<br/>→ init_wrapped/ (pubmed preset)"] --> LOOP
    subgraph LOOP["Every step"]
        Q{"step % 5 == 0?"}
        Q -- no --> PB["PubMed batch: 16 × 1,024 tokens<br/>tier chosen by weighted sampling<br/>cancer_vaccine ×4, immunology ×3,<br/>oncology ×2, vaccinology ×2, general ×1"]
        Q -- yes --> QB["MIRIAD Q&A replay batch<br/>32 × 256, completion-only loss"]
        PB & QB --> FW["forward + CE + aux + z (bf16)"]
        FW --> OPT["AdamW, LR 2e-4, cosine<br/>router-only for first 500 steps (gate LR ×5, rest LR 0)"]
        OPT --> BIAS["update_router_biases()"]
    end
    LOOP --> EV{"every 1,000 steps"}
    EV --> VAL["held-out PubMed CE per tier<br/>+ MIRIAD Q&A CE"]
    VAL --> BEST{"oncology CE improved<br/>and Q&A CE within 5% of step 0?"}
    BEST -- yes --> SB["save best/"]
    LOOP --> TB["time budget: after steps 30–80 measure s/step,<br/>fit total steps into --max-hours"]
```

### DPO (`dpo/dpo_medsparse.py`)

```mermaid
sequenceDiagram
    autonumber
    participant C as Curriculum (training papers)
    participant P as Policy (start checkpoint)
    participant R as Reference (frozen copy)
    participant G as Quality gate (200 held-out Qs)

    Note over C,P: build-pairs
    C->>P: up to 60k unique questions (de-duplicated, tier-ordered)
    P-->>C: own answer per question (T 0.9, top-p 0.95, ≤192 tokens, batched by prompt length)
    C->>C: chosen = reference answer, rejected = own answer<br/>drop if word-F1 > 0.5 or unencodable, unfinished ones dropped at load

    Note over P,G: train
    P->>R: deep copy, freeze
    R-->>P: reference log-probs for every pair (computed once)
    G->>P: step 0: F1, EOS rate, repetition (baseline, saved as best)
    loop 32 pairs per step, 1 epoch
        P->>P: log π(chosen), log π(rejected) (<eos> never scored in rejected)
        P->>P: loss = −log σ(β·[(π_c − r_c) − (π_r − r_r)]) + α·NLL(chosen) + aux + z
        P->>P: AdamW, LR 1e-6 cosine, clip 1.0, update_router_biases()
        alt every 200 steps
            G->>P: answer 200 held-out questions greedily
            G-->>P: save best/ only if F1 rises, EOS rate ≥ start − 0.05, repetition ≤ start + 0.03
        end
    end
```

The released DPO v2 run used β = 0.3, α = 1.0 and LR 1e-6. It ran 1,840 steps on 58,872 pairs and selected step
1,000. The `dpo_medsparse_fixed.py` variant instead freezes the router during DPO and adds a DPOP anchor that penalises
any drop in the chosen answer's log-prob.

## 8. Files and formats

| Artifact | Files | Notes |
|---|---|---|
| Model folder | `model.safetensors`, `config.json` or `model_config.json`, `tokenizer.json` | `resolve_artifacts` prefers `model_config.json`. Loading builds the model on the meta device and then calls `load_state_dict(strict=True, assign=True)`, so any missing or extra key fails loudly. |
| Wrapped model | + `wrapper.json` | Records the transforms, parameter counts and layer types |
| SFT checkpoint | `step_XXXXXXXXX/` + `optimizer.pt`, `trainer_state.json` | Resumable; settings changes on resume must be allowed explicitly |
| PubMed run | `init_wrapped/`, `best/`, `last/` (+ optimizer), `run_summary.json`, `<run>.log` | `last/` is published atomically from `last.staging/` |
| DPO run | `best/` (+ `dpo_eval.json`), `last/`, `dpo_summary.json` | `best/` always exists: it starts as the input model |
| PubMed tokens | `train/<tier>/<file>.bin`, `val/<tier>/<file>.bin`, `done/<file>.json`, `manifest.json` | uint16 streams, documents `title\ncontent<eos>` packed |
| DPO pairs | `pairs_train.jsonl`, `pairs_val.jsonl`, `stats.json` | Fields: `question`, `chosen`, `rejected`, `rejected_eos`, `tier`, `qa_id`, `paper_id`, `overlap_f1` |
| Benchmark report | `report.md`, `results.json`, `miriad_answers.jsonl` | One row per checkpoint; answers side by side |
