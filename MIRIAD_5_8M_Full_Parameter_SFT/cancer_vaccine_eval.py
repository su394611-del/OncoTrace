"""Evaluate MedSparse checkpoints on cancer-vaccine research questions (held-out papers only).

Metrics per model:
  1. MIRIAD held-out answer perplexity per tier (cancer_vaccine, cancer_immunology,
     vaccinology, oncology, replay=general medicine). Only rows from validation
     papers (paper-level split, seed 42, 2%) are used, so these papers were never trained on.
     Watch two things: the cancer_vaccine number should fall, and the replay
     number should not rise much (no forgetting).
  2. Greedy answers to held-out cancer-vaccine questions, written next to the
     reference answer and the source paper URL for expert review.
  3. Optional (--medmcqa): MedMCQA validation questions on cancer / tumour immunology /
     vaccines, scored zero-shot by length-normalised option log-likelihood (chance = 25%).

  python MIRIAD_5_8M_Full_Parameter_SFT/cancer_vaccine_eval.py --project . \
      --data-dir datasets/miriad-cancer-vaccine \
      --model v1=hf_release/medsparse-healthcare-miriad-sft \
      --model wrapped=models/medsparse_miriad_gqa_swa_moe \
      --model vaccine_sft=models/miriad_cancer_vaccine_sft/best --medmcqa --out reports/cancer_vaccine
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_cancer_vaccine_miriad import TIERS, classify  # noqa: E402
from full_sft_miriad import SYSTEM, paper_is_validation, tokenize_qa  # noqa: E402

CANCER_TIERS = ("cancer_vaccine", "cancer_immunology", "oncology")


def held_out_rows(data_dir: Path, per_tier: int, seed: int = 42, val_pct: float = 2.0) -> dict:
    import pyarrow.parquet as pq
    files = sorted((data_dir / "data").glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet shards in {data_dir / 'data'}")
    rows = {t: [] for t in TIERS}
    seen = set()
    for f in files:
        pf = pq.ParquetFile(f)
        cols = [c for c in ("qa_id", "paper_id", "question", "answer", "paper_title", "paper_url",
                            "specialty", "tier") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(columns=cols, batch_size=8192):
            for r in batch.to_pylist():
                key = r.get("qa_id") or r.get("question")
                if key in seen or not paper_is_validation(r, seed, val_pct):
                    continue
                seen.add(key)
                tier = r.get("tier") or classify(r)
                if len(rows[tier]) < per_tier:
                    rows[tier].append(r)
        if all(len(v) >= per_tier for v in rows.values()):
            break
    return rows


def load_model(project: Path, folder: str, device: str):
    sys.path.insert(0, str(project))
    from qa_tester.engine import MedicalQAEngine
    with contextlib.redirect_stdout(io.StringIO()):
        return MedicalQAEngine.from_directory(folder, device=device)


def answer_ppl(engine, rows, seq_len: int):
    import torch
    import torch.nn.functional as F
    nll, n = 0.0, 0
    with torch.no_grad():
        for r in rows:
            z = tokenize_qa(engine.tokenizer, r["question"], r["answer"], seq_len)
            if z is None:
                continue
            x, y = z[0].unsqueeze(0).to(engine.device), z[1].unsqueeze(0).to(engine.device)
            logits = engine.model(x)["logits"].float()
            nll += F.cross_entropy(logits[0], y[0], ignore_index=-100, reduction="sum").item()
            n += int((y != -100).sum())
    return (round(math.exp(nll / n), 3), n) if n else (None, 0)


def token_f1(pred: str, ref: str) -> float:
    p, r = pred.lower().split(), ref.lower().split()
    if not p or not r:
        return 0.0
    common = sum(min(p.count(w), r.count(w)) for w in set(p))
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def medmcqa_items(limit: int, split: str = "validation"):
    from datasets import load_dataset
    ds = load_dataset("openlifescienceai/medmcqa", split=split)
    items = []
    for r in ds:
        opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
        text = " ".join([r["question"] or "", *[o or "" for o in opts], r.get("topic_name") or ""])
        tier = classify({"question": text, "paper_title": ""})
        if tier in ("cancer_vaccine", "cancer_immunology", "oncology", "vaccinology"):
            cop = r["cop"]
            cop = "abcd".index(cop) if isinstance(cop, str) else int(cop)
            items.append({"question": r["question"], "options": opts, "answer": cop, "tier": tier})
        if limit and len(items) >= limit:
            break
    return items


def mcq_accuracy(engine, items):
    """Zero-shot: pick the option with the highest mean token log-likelihood as the assistant answer."""
    import torch
    import torch.nn.functional as F
    tok = engine.tokenizer
    bos = tok.token_to_id("<bos>")
    correct = 0
    with torch.no_grad():
        for it in items:
            prompt = f"### System:\n{SYSTEM}\n\n### User:\n{it['question'].strip()}\n\n### Assistant:\n"
            p_ids = ([bos] if bos is not None else []) + tok.encode(prompt).ids
            scores = []
            for opt in it["options"]:
                o_ids = tok.encode(str(opt or "").strip()).ids or [tok.token_to_id("<eos>")]
                ids = (p_ids + o_ids)[-engine.cfg.max_seq_len:]
                x = torch.tensor([ids[:-1]], device=engine.device)
                logp = F.log_softmax(engine.model(x)["logits"][0].float(), -1)
                tgt = torch.tensor(ids[1:], device=engine.device)
                lp = logp[torch.arange(len(tgt)), tgt][-len(o_ids):]
                scores.append(lp.mean().item())
            correct += int(max(range(4), key=lambda i: scores[i]) == it["answer"])
    return round(100 * correct / max(1, len(items)), 2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--project", required=True, type=Path, help="Healthcare_MoE_QA_Tester folder")
    p.add_argument("--data-dir", required=True, type=Path, help="miriad-cancer-vaccine (or full MIRIAD) folder")
    p.add_argument("--model", action="append", required=True, help="name=folder (repeatable)")
    p.add_argument("--per-tier", type=int, default=200)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--generate", type=int, default=25, help="held-out cancer-vaccine questions to answer")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--medmcqa", action="store_true")
    p.add_argument("--medmcqa-limit", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--out", type=Path, default=Path("reports/cancer_vaccine"))
    a = p.parse_args(argv)

    rows = held_out_rows(a.data_dir, a.per_tier)
    print("[held-out] " + json.dumps({t: len(v) for t, v in rows.items()}), flush=True)
    mcq = medmcqa_items(a.medmcqa_limit) if a.medmcqa else []
    if mcq:
        print(f"[medmcqa] {len(mcq)} cancer/immunology/vaccine validation questions", flush=True)
    results, samples = {}, {}
    for spec in a.model:
        name, folder = spec.split("=", 1)
        engine = load_model(a.project, folder, a.device)
        engine.model.eval()
        res = {"parameters": engine.model.count_parameters()}
        for tier, rs in rows.items():
            res[f"ppl_{tier}"], res[f"tokens_{tier}"] = answer_ppl(engine, rs, a.seq_len)
        gens = []
        for r in rows["cancer_vaccine"][:a.generate]:
            out = engine.answer(r["question"], max_new_tokens=a.max_new_tokens)
            gens.append({"question": r["question"], "model_answer": out.answer, "reference": r["answer"],
                         "paper_title": r.get("paper_title"), "paper_url": r.get("paper_url"),
                         "token_f1": round(token_f1(out.answer, r["answer"]), 3)})
        res["cancer_vaccine_answer_f1"] = round(sum(g["token_f1"] for g in gens) / max(1, len(gens)), 3)
        if mcq:
            res["medmcqa_cancer_vaccine_acc"] = mcq_accuracy(engine, mcq)
        results[name], samples[name] = res, gens
        print(f"[model] {name}: " + json.dumps(res), flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps({"results": results, "held_out_counts":
                                        {t: len(v) for t, v in rows.items()}, "medmcqa_items": len(mcq),
                                        "samples": samples}, indent=2), encoding="utf-8")
    names = list(results)
    metrics = [f"ppl_{t}" for t in TIERS] + ["cancer_vaccine_answer_f1"] + (["medmcqa_cancer_vaccine_acc"] if mcq else [])
    lines = ["# Cancer-vaccine evaluation (held-out MIRIAD papers)", "",
             "Lower perplexity is better; F1 and accuracy are higher-is-better. MedMCQA chance = 25%.", "",
             "| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {m} | " + " | ".join(str(results[n].get(m)) for n in names) + " |" for m in metrics]
    lines += ["", "## Sample answers for expert review", ""]
    for i, base in enumerate(rows["cancer_vaccine"][:a.generate]):
        lines += [f"### {i + 1}. {base['question'].strip()}",
                  f"*Source: {base.get('paper_title') or ''} {base.get('paper_url') or ''}*", "",
                  f"**Reference:** {base['answer'].strip()}", ""]
        for n in names:
            g = samples[n][i]
            lines += [f"**{n}** (F1 {g['token_f1']}): {g['model_answer'].strip()}", ""]
    (a.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
