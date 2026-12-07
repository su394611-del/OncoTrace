"""Benchmark MedSparse / OncoTrace checkpoints (medical, zero-shot, GPU-batched).

  1. miriad_ppl   Perplexity of the published answer on held-out MIRIAD questions (papers never trained on),
                  overall and per tier. Lower is better.
  2. miriad_gen   Greedy answers to held-out questions vs the reference: token F1, ROUGE-L, share of answers
                  that end on their own (EOS), repeated 4-gram rate, mean length.
  3. medmcqa      MedMCQA validation (4 options, chance 25%): all questions + oncology/immunology subset.
  4. pubmedqa     PubMedQA pqa_labeled (yes/no/maybe from the abstract; majority "yes" = 55.2%).
  5. mmlu_med     MMLU medical subjects (4 options, chance 25%).

Multiple choice is scored like cancer_vaccine_eval.py: the option with the highest mean token
log-likelihood as the assistant's answer wins.

Run from the project root:
  python dpo/bench_medsparse.py --pairs datasets/dpo_pairs_v2 --out reports/bench_medsparse
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MIRIAD_5_8M_Full_Parameter_SFT"))
sys.path.insert(0, str(ROOT / "dpo"))

from full_sft_miriad import SYSTEM, tokenize_qa  # noqa: E402
from dpo_medsparse import _f1, _rep4, _toks, amp_ctx, generate_same_length  # noqa: E402

DEFAULT_MODELS = [
    "v1_released=models/medsparse-healthcare-miriad-sft",
    "pubmed_pt=models/pubmed_gpu_20261206_1315/best",
    "sft_best=models/pubmed_miriad_sft/best",
    "sft_final=models/pubmed_miriad_sft/step_000018896",
    "dpo_v1=models/oncotrace_dpo/best",
    "dpo_v2=models/oncotrace_dpo_v2/best",
]
MMLU_MED = ["anatomy", "clinical_knowledge", "college_biology", "college_medicine",
            "medical_genetics", "professional_medicine"]


def log(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def rouge_l(a, b):
    a, b = _toks(a), _toks(b)
    if not a or not b:
        return 0.0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    l = dp[-1]
    if not l:
        return 0.0
    p, r = l / len(a), l / len(b)
    return 2 * p * r / (p + r)


# ----------------------------------------------------------------------------- datasets
def load_medmcqa(limit):
    from datasets import load_dataset
    from build_cancer_vaccine_miriad import classify
    items = []
    for r in load_dataset("openlifescienceai/medmcqa", split="validation"):
        opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
        cop = r["cop"]
        cop = "abcd".index(cop) if isinstance(cop, str) else int(cop)
        text = " ".join([r["question"] or "", *[o or "" for o in opts], r.get("topic_name") or ""])
        tier = classify({"question": text, "paper_title": ""})
        items.append({"question": r["question"] or "", "options": [str(o or "") for o in opts], "answer": cop,
                      "group": "oncology" if tier in ("cancer_vaccine", "cancer_immunology", "oncology") else "other"})
        if limit and len(items) >= limit:
            break
    return items


def load_pubmedqa(limit):
    from datasets import load_dataset
    items = []
    for r in load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"):
        ctx = " ".join(r["context"]["contexts"])
        items.append({"question": f"Abstract: {ctx}\n\nQuestion: {r['question']}\nAnswer yes, no or maybe.",
                      "options": ["Yes.", "No.", "Maybe."], "answer": ["yes", "no", "maybe"].index(r["final_decision"]),
                      "group": "all"})
        if limit and len(items) >= limit:
            break
    return items


def load_mmlu(limit):
    from datasets import load_dataset
    items = []
    for subj in MMLU_MED:
        for r in load_dataset("cais/mmlu", subj, split="test"):
            items.append({"question": r["question"], "options": [str(c) for c in r["choices"]],
                          "answer": int(r["answer"]), "group": subj})
    if limit:
        items = items[:limit]
    return items


# ----------------------------------------------------------------------------- scoring
def encode_or_none(tok, text):
    try:
        return tok.encode(text).ids
    except Exception:
        return None


def mc_accuracy(model, tok, items, device, amp, batch_q=16, max_prompt=420):
    """Batched option scoring: mean log-prob of each option's tokens after the prompt."""
    import torch
    import torch.nn.functional as F
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    max_len = model.cfg.max_seq_len
    correct, total, skipped = defaultdict(int), defaultdict(int), 0
    prepared = []
    for it in items:
        prompt = f"### System:\n{SYSTEM}\n\n### User:\n{it['question'].strip()}\n\n### Assistant:\n"
        p = encode_or_none(tok, prompt)
        opts = [encode_or_none(tok, o.strip()) for o in it["options"]]
        if p is None or any(o is None for o in opts):
            skipped += 1
            continue
        p = ([bos] if bos is not None else []) + p
        if len(p) > max_prompt:                      # keep the end (question + assistant tag)
            p = p[-max_prompt:]
        opts = [(o or [eos])[:64] for o in opts]
        prepared.append((p, opts, it["answer"], it["group"]))
    model.eval()
    with torch.no_grad():
        for s in range(0, len(prepared), batch_q):
            chunk = prepared[s:s + batch_q]
            seqs, meta = [], []
            for qi, (p, opts, _, _) in enumerate(chunk):
                for oi, o in enumerate(opts):
                    ids = (p + o)[-max_len:]
                    seqs.append(ids)
                    meta.append((qi, oi, len(o)))
            T = max(len(x) for x in seqs) - 1
            X = torch.zeros(len(seqs), T, dtype=torch.long)
            Y = torch.full((len(seqs), T), -100, dtype=torch.long)
            for i, (ids, (_, _, ol)) in enumerate(zip(seqs, meta)):
                n = len(ids) - 1
                X[i, :n] = torch.tensor(ids[:-1])
                tgt = torch.tensor(ids[1:])
                tgt[:n - ol] = -100                  # score only the option tokens
                Y[i, :n] = tgt
            X, Y = X.to(device), Y.to(device)
            with amp_ctx(device, amp):
                logits = model(X)["logits"]
            nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), Y.reshape(-1),
                                  ignore_index=-100, reduction="none").view(Y.shape)
            mean_lp = -(nll.sum(1) / (Y != -100).sum(1).clamp(min=1))
            scores = defaultdict(dict)
            for i, (qi, oi, _) in enumerate(meta):
                scores[qi][oi] = float(mean_lp[i])
            for qi, (_, opts, ans, grp) in enumerate(chunk):
                pred = max(scores[qi], key=scores[qi].get)
                for g in ("all", grp) if grp != "all" else ("all",):
                    total[g] += 1
                    correct[g] += int(pred == ans)
    acc = {g: round(100 * correct[g] / total[g], 2) for g in total}
    return {"acc": acc, "n": dict(total), "skipped": skipped}


def miriad(model, tok, pairs, device, amp, n_gen, max_new, seq_len=512):
    import torch
    import torch.nn.functional as F
    nll, ntok = defaultdict(float), defaultdict(int)
    items = []
    for p in pairs:
        try:
            r = tokenize_qa(tok, p["question"], p["chosen"], seq_len)
        except Exception:
            r = None
        if r:
            items.append((r[0], r[1], p["tier"]))
    model.eval()
    with torch.no_grad():
        for s in range(0, len(items), 64):
            b = items[s:s + 64]
            T = max(x.numel() for x, _, _ in b)
            X = torch.zeros(len(b), T, dtype=torch.long)
            Y = torch.full((len(b), T), -100, dtype=torch.long)
            for i, (x, y, _) in enumerate(b):
                X[i, :x.numel()] = x
                Y[i, :y.numel()] = y
            X, Y = X.to(device), Y.to(device)
            with amp_ctx(device, amp):
                lg = model(X)["logits"]
            l = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), Y.reshape(-1), ignore_index=-100,
                                reduction="none").view(Y.shape)
            for i, (_, _, tier) in enumerate(b):
                m = Y[i] != -100
                for k in ("all", tier):
                    nll[k] += float(l[i][m].sum())
                    ntok[k] += int(m.sum())
    ppl = {k: round(math.exp(nll[k] / ntok[k]), 3) for k in nll}

    gen = random.Random(7).sample(pairs, min(n_gen, len(pairs)))
    eos, bos = tok.token_to_id("<eos>"), tok.token_to_id("<bos>")
    buckets = defaultdict(list)
    for p in gen:
        ids = encode_or_none(tok, f"### System:\n{SYSTEM}\n\n### User:\n{p['question'].strip()}\n\n### Assistant:\n")
        if ids is not None:
            buckets[len(ids) + (bos is not None)].append((([bos] if bos is not None else []) + ids, p))
    sc, samples = defaultdict(list), []
    with torch.no_grad():
        for grp in buckets.values():
            for s in range(0, len(grp), 64):
                chunk = grp[s:s + 64]
                outs = generate_same_length(model, [c[0] for c in chunk], max_new, eos, 0.0, 1.0, device, amp, None)
                for (_, p), g in zip(chunk, outs):
                    text, ref = tok.decode(g).strip(), p["chosen"]
                    sc["f1"].append(_f1(text, ref))
                    sc["rougeL"].append(rouge_l(text, ref))
                    sc["eos"].append(float(len(g) < max_new))
                    sc["rep4"].append(_rep4(text))
                    sc["len"].append(len(g))
                    samples.append({"question": p["question"], "reference": ref, "answer": text, "tier": p["tier"]})
    gen_scores = {k: round(sum(v) / len(v), 4) for k, v in sc.items()}
    return ppl, gen_scores, samples


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", help="name=folder (repeatable); default: all six OncoTrace checkpoints")
    ap.add_argument("--pairs", default="datasets/dpo_pairs_v2", help="folder with pairs_val.jsonl (held-out MIRIAD)")
    ap.add_argument("--out", default="reports/bench_medsparse")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gen", type=int, default=200, help="held-out questions to answer")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0, help="cap items per benchmark (smoke test)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["medmcqa", "pubmedqa", "mmlu_med", "miriad"])
    a = ap.parse_args()

    from qa_tester.engine import MedicalQAEngine
    import contextlib, io  # noqa: E401
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = [json.loads(l) for l in open(Path(a.pairs) / "pairs_val.jsonl", encoding="utf-8")]
    if a.limit:
        pairs = pairs[:a.limit]
    bench = {}
    for name, fn in (("medmcqa", load_medmcqa), ("pubmedqa", load_pubmedqa), ("mmlu_med", load_mmlu)):
        if name in a.skip:
            continue
        try:
            bench[name] = fn(a.limit)
            log(stage="dataset", name=name, items=len(bench[name]))
        except Exception as e:
            log(stage="dataset", name=name, error=f"{type(e).__name__}: {e}"[:300])
    if "pubmedqa" in bench:
        yes = sum(it["answer"] == 0 for it in bench["pubmedqa"]) / max(1, len(bench["pubmedqa"]))
        log(stage="baseline", pubmedqa_majority_yes=round(100 * yes, 2))

    results, all_samples = {}, {}
    for spec in (a.model or DEFAULT_MODELS):
        name, folder = spec.split("=", 1)
        if not (Path(folder) / "model.safetensors").exists() and not (Path(folder) / "model.pt").exists():
            log(stage="skip-model", name=name, reason=f"not found: {folder}")
            continue
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            e = MedicalQAEngine.from_directory(folder, device=a.device)
        model, tok, device = e.model, e.tokenizer, e.device
        res = {"folder": folder, "params": model.count_parameters()}
        if "miriad" not in a.skip:
            ppl, gen, samples = miriad(model, tok, pairs, device, a.bf16, a.gen, a.max_new)
            res["miriad_ppl"], res["miriad_gen"] = ppl, gen
            all_samples[name] = samples
        for bname, items in bench.items():
            res[bname] = mc_accuracy(model, tok, items, device, a.bf16)
        res["seconds"] = round(time.time() - t0)
        results[name] = res
        log(stage="model", name=name, **{k: v for k, v in res.items() if k != "folder"})
        del e, model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(out / "miriad_answers.jsonl", "w", encoding="utf-8") as fh:
        names = list(all_samples)
        for i in range(len(all_samples[names[0]]) if names else 0):
            row = {k: all_samples[names[0]][i][k] for k in ("question", "reference", "tier")}
            row.update({n: all_samples[n][i]["answer"] for n in names if i < len(all_samples[n])})
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def g(r, *path):
        for k in path:
            if not isinstance(r, dict) or k not in r:
                return "-"
            r = r[k]
        return r
    head = ["model", "MIRIAD ppl ↓", "F1 ↑", "ROUGE-L ↑", "stops ↑", "repeat ↓",
            "MedMCQA ↑", "MedMCQA onc ↑", "PubMedQA ↑", "MMLU-med ↑"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n, r in results.items():
        lines.append("| " + " | ".join(str(x) for x in [
            n, g(r, "miriad_ppl", "all"), g(r, "miriad_gen", "f1"), g(r, "miriad_gen", "rougeL"),
            g(r, "miriad_gen", "eos"), g(r, "miriad_gen", "rep4"), g(r, "medmcqa", "acc", "all"),
            g(r, "medmcqa", "acc", "oncology"), g(r, "pubmedqa", "acc", "all"), g(r, "mmlu_med", "acc", "all")]) + " |")
    lines.append("\nChance: MedMCQA / MMLU 25%; PubMedQA majority answer (yes) "
                 + (f"{round(100 * yes, 1)}%" if "pubmedqa" in bench else "n/a") + ".")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
