"""Show model answers next to MIRIAD reference answers on held-out questions.

For each question it prints the reference answer, the model's generated answer and
the model's perplexity on the reference answer (lower = the model finds the true
answer more likely). Optionally compares against a baseline checkpoint, e.g. your
original models\\medical_sft, so you can see what MIRIAD training changed.

Held-out rule: the same paper-level split as full_sft_miriad.py
(paper_is_validation: blake2b of seed + paper_id, 2% of papers, seed 42), so every
question shown comes from a paper the training run never trains on.

Runs on CPU by default so it does not compete with training for the GPU.

Example (PowerShell, from the Healthcare_MoE_QA_Tester folder):
    .\\.venv\\Scripts\\python.exe check_miriad_outputs.py `
        --checkpoint models\\miriad_full_sft_run1\\best `
        --model-dir models\\medical_sft `
        --data-dir datasets\\miriad-5.8M `
        --baseline models\\medical_sft --n 20
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from pathlib import Path

SYSTEM_PROMPT = "Provide accurate educational medical information, and acknowledge uncertainty."


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Folder with model.safetensors (step_* or best)")
    p.add_argument("--model-dir", required=True, help="Folder with config.json and tokenizer.json (e.g. models\\medical_sft)")
    p.add_argument("--data-dir", required=True, help="MIRIAD folder containing the parquet shards")
    p.add_argument("--baseline", help="Optional second checkpoint folder to compare against")
    p.add_argument("--repo-root", default=".", help="Folder containing medsparse/ if it is not installed")
    p.add_argument("--n", type=int, default=20, help="Number of held-out questions")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-pct", type=float, default=2.0, help="Must match full_sft_miriad.py --val-percent")
    p.add_argument("--seq-len", type=int, default=192, help="Scoring window; matches your training --seq-len")
    p.add_argument("--max-new", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (repeatable)")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--repetition-penalty", type=float, default=1.2)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--out", default="miriad_outputs.md")
    return p.parse_args()


# ----------------------------------------------------------------- model loading
def load_model(ckpt_dir: Path, model_dir: Path, device: str):
    import torch
    from safetensors.torch import load_file
    from medsparse import MixtralLM, ModelConfig

    cfg_path = next((d / n for d in (ckpt_dir, model_dir) for n in ("config.json", "model_config.json")
                     if (d / n).is_file()), None)
    if cfg_path is None:
        sys.exit(f"No config.json in {ckpt_dir} or {model_dir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    allowed = {f.name for f in dataclasses.fields(ModelConfig)}
    cfg = ModelConfig(**{k: v for k, v in raw.items() if k in allowed})
    cfg.gradient_checkpointing = False
    weights = ckpt_dir / "model.safetensors"
    if not weights.is_file():
        sys.exit(f"No model.safetensors in {ckpt_dir}")
    state = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in load_file(str(weights)).items()}
    model = MixtralLM(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        sys.exit(f"{weights} does not match the model. missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.to(device).eval(), cfg


def logits_of(model, ids):
    out = model(ids)
    return out["logits"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)


# ----------------------------------------------------------------- data
def paper_is_validation(row: dict, seed: int, percent: float) -> bool:
    """Exact copy of the split rule in full_sft_miriad.py (paper-level, so no paper
    contributes questions to both training and validation)."""
    import hashlib
    paper = str(row.get("paper_id") or "").strip()
    identity = paper if paper else str(row.get("qa_id") or row.get("question") or "")
    digest = hashlib.blake2b(f"{seed}:{identity}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64 < percent / 100.0


def held_out_rows(data_dir: Path, n: int, seed: int, val_pct: float):
    import pyarrow.parquet as pq

    shards = sorted(data_dir.rglob("*.parquet"))
    if not shards:
        sys.exit(f"No .parquet files under {data_dir}")
    rows, scanned = [], 0
    for shard in shards:
        pf = pq.ParquetFile(str(shard))
        cols = [c for c in ("qa_id", "paper_id", "question", "answer", "paper_title", "specialty")
                if c in pf.schema_arrow.names]
        if "question" not in cols or "answer" not in cols:
            sys.exit(f"{shard.name} has no question/answer columns: {pf.schema_arrow.names}")
        for batch in pf.iter_batches(columns=cols, batch_size=4096):
            for r in batch.to_pylist():
                scanned += 1
                q, a = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
                if q and a and paper_is_validation(r, seed, val_pct):
                    rows.append({**r, "question": q, "answer": a})
                    if len(rows) >= n:
                        return rows, scanned
    return rows, scanned


# ----------------------------------------------------------------- scoring + generation
def answer_perplexity(model, tokenizer, q, a, seq_len, device):
    import torch.nn.functional as F
    from medsparse.medical_data import tokenize_example
    x, y = tokenize_example(tokenizer, q, a, seq_len=seq_len)
    logits = logits_of(model, x.unsqueeze(0).to(device)).float()
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1),
                          ignore_index=-100, reduction="sum").item()
    tokens = int((y != -100).sum())
    return math.exp(nll / tokens), nll, tokens


def generate(model, tokenizer, question, cfg, a, device):
    import torch
    bos, eos = tokenizer.token_to_id("<bos>"), tokenizer.token_to_id("<eos>")
    header = f"### System:\n{SYSTEM_PROMPT}\n\n### User:\n{question}\n\n### Assistant:\n"
    ids = ([bos] if bos is not None else []) + tokenizer.encode(header).ids
    ids = ids[-(cfg.max_seq_len - a.max_new):]
    out = []
    gen = torch.Generator().manual_seed(a.seed)
    with torch.no_grad():
        for _ in range(a.max_new):
            logits = logits_of(model, torch.tensor([ids + out], device=device))[0, -1].float().cpu()
            if a.repetition_penalty != 1.0 and out:
                prev = torch.tensor(sorted(set(out)))
                vals = logits[prev]
                logits[prev] = torch.where(vals > 0, vals / a.repetition_penalty, vals * a.repetition_penalty)
            if a.temperature <= 0:
                nxt = int(logits.argmax())
            else:
                top = torch.topk(logits / a.temperature, min(a.top_k, logits.numel()))
                nxt = int(top.indices[torch.multinomial(torch.softmax(top.values, -1), 1, generator=gen)])
            if nxt == eos:
                break
            out.append(nxt)
    return tokenizer.decode(out).strip()


def overlap_f1(pred: str, ref: str) -> float:
    words = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    p, r = words(pred), words(ref)
    if not p or not r:
        return 0.0
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


# ----------------------------------------------------------------- main
def main():
    a = parse_args()
    sys.path.insert(0, str(Path(a.repo_root).resolve()))
    try:
        import torch  # noqa: F401
        from medsparse.data import get_tokenizer
    except ImportError as exc:
        sys.exit(f"Import failed ({exc}). Activate your .venv and pass --repo-root to the folder containing medsparse/")

    model_dir = Path(a.model_dir)
    tok_path = next((p for p in (Path(a.checkpoint) / "tokenizer.json", model_dir / "tokenizer.json") if p.is_file()), None)
    if tok_path is None:
        sys.exit("tokenizer.json not found in --checkpoint or --model-dir")
    tokenizer = get_tokenizer(str(tok_path))

    models = {"model": load_model(Path(a.checkpoint), model_dir, a.device)}
    if a.baseline:
        models["baseline"] = load_model(Path(a.baseline), model_dir, a.device)
    for name, (_, cfg) in models.items():
        if tokenizer.get_vocab_size() != cfg.vocab_size:
            sys.exit(f"{name}: tokenizer vocab {tokenizer.get_vocab_size()} != model vocab {cfg.vocab_size}")

    rows, scanned = held_out_rows(Path(a.data_dir), a.n, a.seed, a.val_pct)
    print(f"{len(rows)} held-out questions (scanned {scanned:,} rows)\n")

    totals = {name: [0.0, 0, 0.0] for name in models}  # nll, tokens, f1 sum
    lines = [f"# MIRIAD held-out check: {Path(a.checkpoint).name}", "",
             f"{len(rows)} questions, decoding: {'greedy' if a.temperature <= 0 else f'temperature {a.temperature}'}, "
             f"repetition penalty {a.repetition_penalty}, max {a.max_new} new tokens.", ""]
    for i, r in enumerate(rows, 1):
        lines += [f"## {i}. {r['question']}", ""]
        if r.get("specialty") or r.get("paper_title"):
            lines += [f"*{r.get('specialty') or ''} — {r.get('paper_title') or ''}*", ""]
        lines += [f"**Reference:** {r['answer']}", ""]
        print(f"[{i}/{len(rows)}] {r['question'][:90]}")
        for name, (model, cfg) in models.items():
            try:
                ppl, nll, toks = answer_perplexity(model, tokenizer, r["question"], r["answer"], a.seq_len, a.device)
            except Exception as exc:  # e.g. a character the tokenizer cannot encode
                ppl, nll, toks = float("nan"), 0.0, 0
                print(f"    {name}: could not score reference ({exc})")
            text = generate(model, tokenizer, r["question"], cfg, a, a.device)
            f1 = overlap_f1(text, r["answer"])
            t = totals[name]
            t[0] += nll; t[1] += toks; t[2] += f1
            lines += [f"**{name}** (perplexity on reference {ppl:.1f}, word overlap {f1:.2f}): {text}", ""]
            print(f"    {name}: ppl {ppl:.1f} | overlap {f1:.2f} | {text[:100]}")
        lines.append("")

    summary = ["## Summary", "", "| | Perplexity on reference answers | Mean word overlap |", "|---|---|---|"]
    for name, (nll, toks, f1) in totals.items():
        ppl = f"{math.exp(nll / toks):.2f}" if toks else "n/a"
        summary.append(f"| {name} | {ppl} | {f1 / max(len(rows), 1):.3f} |")
    lines[4:4] = summary + [""]
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(summary))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
