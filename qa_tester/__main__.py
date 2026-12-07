"""Command-line interface for downloading and testing the custom Healthcare MoE model."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import sys

from .engine import DEFAULT_REPO, MedicalQAEngine, ModelSetupError, resolve_artifacts
from .config import ModelConfig

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_MODEL_DIR = MODELS_DIR / "miriad_full_sft_run1" / "best"


def make_parser():
    parser = argparse.ArgumentParser(
        prog="python -m qa_tester",
        description="Offline medical Q&A with the native PyTorch Hugging Face Healthcare MoE checkpoint")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="Download model files from Hugging Face")
    d.add_argument("--repo", default=DEFAULT_REPO)
    d.add_argument("--out", default=MODELS_DIR / "miriad_hf")
    d.add_argument("--revision", default=None, help="Optional revision or commit hash")

    ins = sub.add_parser("inspect", help="Validate model assets and summarize architecture (no weight allocation)")
    ins.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)

    for name in ("ask", "interactive", "batch"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
        p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        p.add_argument("--max-new-tokens", type=int, default=96)
        p.add_argument("--temperature", type=float, default=0.0, help="0 is greedy; >0 enables sampling")
        p.add_argument("--top-k", type=int, default=40)
        p.add_argument("--top-p", type=float, default=1.0)
        p.add_argument("--prefill-chunk", type=int, default=128)
        p.add_argument("--seed", type=int, default=42)
        # --- Attention / GQA overrides ---
        p.add_argument("--attention-mode", default=None, choices=["global", "sliding", "hybrid"],
                       help="Override attention_mode from config.json. "
                            "'sliding' uses bounded local attention (memory-efficient long contexts).")
        p.add_argument("--sliding-window", type=int, default=None,
                       help="Override sliding_window (in tokens). "
                            "Used by sliding layers (--attention-mode sliding or hybrid).")
        p.add_argument("--num-kv-heads", type=int, default=None,
                       help="Override num_kv_heads (GQA group size). Must divide num_heads from config.")
        if name == "ask":
            p.add_argument("--question", required=True)
        if name == "batch":
            p.add_argument("--questions", default="examples/questions.jsonl")
            p.add_argument("--output", default="results/medical_qa_results.jsonl")
            p.add_argument("--limit", type=int, default=0, help="0 = all questions")
    return parser


def download(args):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ModelSetupError("Install huggingface_hub: python -m pip install -r requirements.txt") from e
    dest = Path(args.out).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo} to {dest}.", flush=True)
    try:
        path = snapshot_download(repo_id=args.repo, local_dir=str(dest), revision=args.revision)
    except Exception as e:
        raise ModelSetupError(
            f"Hugging Face download failed: {e}\n"
            "If gated/private, sign in with `hf auth login` or set HF_TOKEN; "
            "ensure the repo exists and your account has access.") from e
    print("Snapshot directory:", path)
    resolve_artifacts(path)
    print("Checkpoint, config, and tokenizer located. Next: python -m qa_tester inspect")


def inspect(args):
    folder, config_file, tok_file, ckpt_file = resolve_artifacts(args.model_dir)
    cfg = ModelConfig.from_json(config_file)
    from .model import MixtralLM
    import torch
    with torch.device("meta"):
        model = MixtralLM(cfg)
    print(json.dumps({"directory": str(folder), "config": config_file.name,
                      "tokenizer": tok_file.name, "checkpoint": ckpt_file.name,
                      "checkpoint_size_gib": round(ckpt_file.stat().st_size/(1024**3), 3),
                      "parameters": model.count_parameters(), "num_layers": cfg.num_layers,
                      "experts": cfg.num_experts, "top_k_experts": cfg.top_k,
                      "max_seq_len": cfg.max_seq_len, "vocab_size": cfg.vocab_size,
                      "attention_mode": cfg.attention_mode,
                      "sliding_window": cfg.sliding_window,
                      "num_heads": cfg.num_heads, "num_kv_heads": cfg.num_kv_heads,
                      "gqa_ratio": cfg.num_heads // cfg.num_kv_heads}, indent=2))
    from .engine import check_tokenizer
    check_tokenizer(tok_file, cfg.vocab_size)
    print("Tokenizer vocabulary and EOS verified. Run 'ask' or 'batch' to check weight compatibility.")


def normalized_words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def lexical_f1(answer, reference):
    """Approximate word-overlap diagnostic only; not a clinical-accuracy measure."""
    from collections import Counter
    a, b = Counter(normalized_words(answer)), Counter(normalized_words(reference))
    if not a or not b:
        return 0.0
    n = sum((a & b).values())
    p, r = n/sum(a.values()), n/sum(b.values())
    return round(2*p*r/(p+r), 4) if p+r else 0.0


def _apply_config_overrides(model_dir: str, args):
    """Apply CLI overrides to the model config before the engine is built.

    Returns a patched ModelConfig (or None if no overrides given)."""
    import json as _json
    from pathlib import Path as _Path
    from .config import ModelConfig as _MC
    from .engine import resolve_artifacts as _resolve

    _overrides = []
    if args.attention_mode is not None:
        _overrides.append(("attention_mode", args.attention_mode))
    if args.sliding_window is not None:
        _overrides.append(("sliding_window", args.sliding_window))
    if args.num_kv_heads is not None:
        _overrides.append(("num_kv_heads", args.num_kv_heads))
    if not _overrides:
        return None

    _folder, _config_file, _, _ = _resolve(model_dir)
    _cfg = _MC.from_json(_config_file)
    for _k, _v in _overrides:
        if _k == "num_kv_heads" and _cfg.num_heads % _v:
            raise ValueError(f"--num-kv-heads {_v} does not divide num_heads={_cfg.num_heads}")
        setattr(_cfg, _k, _v)
    print(f"[config-override] attention_mode={_cfg.attention_mode} sliding_window={_cfg.sliding_window} "
          f"num_kv_heads={_cfg.num_kv_heads} num_heads={_cfg.num_heads} "
          f"num_experts={_cfg.num_experts} top_k={_cfg.top_k}", flush=True)
    return _cfg


def run(args):
    import torch
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    _cfg_override = _apply_config_overrides(args.model_dir, args)
    engine = MedicalQAEngine.from_directory(
        args.model_dir, args.device, config_override=_cfg_override)
    kw = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
              top_k=args.top_k, top_p=args.top_p, prefill_chunk=args.prefill_chunk)
    disclaimer = "Research prototype — generated answers must NOT be used for diagnosis or treatment."
    print("\n"+disclaimer+"\n", flush=True)
    if args.command == "ask":
        out = engine.answer(args.question, **kw)
        print(f"QUESTION: {args.question}\nANSWER: {out.answer or '[no text generated]'}")
        print(f"\nTokens: {out.prompt_tokens} prompt / {out.output_tokens} output | "
              f"Time: {out.duration_seconds:.2f}s | Stop: {out.stop_reason}")
        return
    if args.command == "interactive":
        print("Type a medical knowledge question. Enter 'exit' to quit.\n")
        while True:
            try:
                question = input("QUESTION> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                return
            if question.casefold() in {"exit", "quit", ":q"}:
                return
            if not question:
                continue
            try:
                out = engine.answer(question, **kw)
                print(f"ANSWER> {out.answer or '[no text generated]'}\n"
                      f"({out.output_tokens} tokens, {out.duration_seconds:.2f}s)\n")
            except (ModelSetupError, ValueError) as e:
                print("INPUT ERROR:", e, file=sys.stderr)
        return
    if args.limit < 0:
        raise ValueError("--limit must be 0 or a positive integer")
    source = Path(args.questions)
    if not source.exists():
        raise ModelSetupError(f"Question file missing: {source}")
    items = []
    for lineno, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict) or not isinstance(obj.get("question"), str) or not obj["question"].strip():
            raise ValueError(f"Question file line {lineno} needs a nonempty 'question' string")
        items.append(obj)
        if args.limit and len(items) >= args.limit:
            break
    if not items:
        raise ModelSetupError("No questions found")
    outpath = Path(args.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    csvpath = outpath.with_suffix(".csv")
    records = []
    for idx, question_data in enumerate(items, 1):
        question = question_data["question"]
        print(f"\n[{idx}/{len(items)}] QUESTION: {question}", flush=True)
        try:
            generated = engine.answer(question, **kw)
            answer = generated.answer
            print("ANSWER:", answer or "[no text generated]", flush=True)
            record = {"id": question_data.get("id", f"q{idx:03d}"),
                      "category": question_data.get("category", ""),
                      "question": question, "answer": answer,
                      "reference_answer": question_data.get("reference_answer", ""),
                      "token_f1_diagnostic": lexical_f1(answer, question_data["reference_answer"])
                      if question_data.get("reference_answer") else None,
                      "status": "generated", "prompt_tokens": generated.prompt_tokens,
                      "output_tokens": generated.output_tokens,
                      "seconds": generated.duration_seconds, "stop_reason": generated.stop_reason,
                      "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        except (ValueError, ModelSetupError, RuntimeError) as exc:
            print("ERROR:", exc, flush=True)
            record = {"id": question_data.get("id", f"q{idx:03d}"),
                      "category": question_data.get("category", ""), "question": question,
                      "answer": "", "reference_answer": question_data.get("reference_answer", ""),
                      "token_f1_diagnostic": None, "status": "error", "error": str(exc),
                      "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        records.append(record)
    outpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records)+"\n", encoding="utf-8")
    fields = ["id", "category", "question", "answer", "reference_answer", "token_f1_diagnostic",
              "status", "prompt_tokens", "output_tokens", "seconds", "stop_reason", "error", "timestamp_utc"]
    with csvpath.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    summaries = [r["token_f1_diagnostic"] for r in records if r.get("token_f1_diagnostic") is not None]
    summary = {
        "model_directory": str(Path(args.model_dir).resolve()),
        "questions_total": len(records),
        "answers_generated": sum(r["status"] == "generated" for r in records),
        "errors": sum(r["status"] == "error" for r in records),
        "references_evaluated": len(summaries),
        "mean_lexical_token_f1_diagnostic": round(sum(summaries)/len(summaries), 4) if summaries else None,
        "note": "Word overlap is NOT a measure of medical accuracy or patient safety; human review is required."
    }
    summary_path = outpath.with_name(outpath.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {len(records)} results to {outpath}, {csvpath}, and {summary_path}")
    print("Lexical overlap is not a medical-quality score. Review every answer against qualified references.")


def main(argv=None):
    p = make_parser()
    args = p.parse_args(argv)
    try:
        if args.command == "download":
            download(args)
        elif args.command == "inspect":
            inspect(args)
        else:
            run(args)
    except (ModelSetupError, ValueError, FileNotFoundError, OSError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    return 0

if __name__ == "__main__":
    sys.exit(main())
