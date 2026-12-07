"""Held-out accuracy evaluation for MedSparse checkpoints (CPU-friendly).

Data: datasets/dpo_pairs/pairs_val.jsonl -- questions from MIRIAD papers held out of SFT and DPO
(paper-level split, seed 42), each with its published reference answer.

  1. Reference-answer perplexity on all held-out questions (lower = model finds the published answer more likely)
  2. Greedy generation on a tier-stratified sample, scored against the reference:
     token F1, ROUGE-L F1, length, finished-with-EOS rate, repeated 4-gram rate
"""
import json, math, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/claude/dpo_work")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "MIRIAD_5_8M_Full_Parameter_SFT")); sys.path.insert(0, str(ROOT / "dpo"))
import torch
import torch.nn.functional as F
from full_sft_miriad import tokenize_qa, SYSTEM
from dpo_medsparse import generate_same_length
from qa_tester.engine import MedicalQAEngine

torch.set_num_threads(2)
M = Path("/mnt/user-data/uploads/Medsparse_AWS_run_20261207/models")
MODELS = {
    "v1_released":   M / "medsparse-healthcare-miriad-sft",
    "pubmed_pt":     M / "pubmed_gpu_20261206_1315/best",
    "sft_best_step1": M / "pubmed_miriad_sft/best",
    "sft_final":     M / "pubmed_miriad_sft/step_000018896",
    "dpo_best":      M / "oncotrace_dpo/best",
}
N_GEN, MAX_NEW, SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 150, 120, 512
OUT = Path("/home/claude/eval/out"); OUT.mkdir(parents=True, exist_ok=True)

val = [json.loads(l) for l in open("/mnt/user-data/uploads/Medsparse_AWS_run_20261207/datasets/dpo_pairs/pairs_val.jsonl")]
N_PPL = int(sys.argv[2]) if len(sys.argv) > 2 else 300
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None
ppl_val = random.Random(11).sample(val, min(N_PPL, len(val)))
rng = random.Random(7)
by_tier = defaultdict(list)
for i, p in enumerate(val): by_tier[p["tier"]].append(i)
gen_idx = []
for t, idx in sorted(by_tier.items()):          # stratified by tier, proportional
    k = max(1, round(N_GEN * len(idx) / len(val)))
    gen_idx += rng.sample(idx, min(k, len(idx)))
gen_idx = sorted(gen_idx)[:N_GEN]
ppl_val = [val[i] for i in gen_idx]   # same 50 questions for perplexity and generation

def toks(s): return s.lower().replace(".", " ").replace(",", " ").split()
def f1(a, b):
    a, b = toks(a), toks(b)
    if not a or not b: return 0.0
    c = sum((Counter(a) & Counter(b)).values())
    if c == 0: return 0.0
    p, r = c / len(a), c / len(b); return 2 * p * r / (p + r)
def rougeL(a, b):
    a, b = toks(a), toks(b)
    if not a or not b: return 0.0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]; dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1]); prev = cur
    l = dp[-1]
    if l == 0: return 0.0
    p, r = l / len(a), l / len(b); return 2 * p * r / (p + r)
def rep4(s):
    t = toks(s); g = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return 0.0 if not g else 1 - len(set(g)) / len(g)

results, gens = {}, defaultdict(dict)
for name, path in MODELS.items():
    if ONLY and name not in ONLY: continue
    t0 = time.time()
    e = MedicalQAEngine.from_directory(path, device="cpu")
    model, tok = e.model.eval(), e.tokenizer
    # 1. reference-answer NLL (token-weighted), per tier
    nll, ntok = defaultdict(float), defaultdict(int)
    items = []
    for p in ppl_val:
        try: r = tokenize_qa(tok, p["question"], p["chosen"], SEQ)
        except Exception: r = None
        if r: items.append((r[0], r[1], p["tier"]))
    with torch.no_grad():
        for s in range(0, len(items), 16):
            b = items[s:s + 16]; T = max(x.numel() for x, _, _ in b)
            X = torch.zeros(len(b), T, dtype=torch.long); Y = torch.full((len(b), T), -100, dtype=torch.long)
            for i, (x, y, _) in enumerate(b): X[i, :x.numel()] = x; Y[i, :y.numel()] = y
            lg = model(X)["logits"].float()
            l = F.cross_entropy(lg.view(-1, lg.size(-1)), Y.view(-1), ignore_index=-100, reduction="none").view(Y.shape)
            for i, (_, y, tier) in enumerate(b):
                m = Y[i] != -100
                for key in ("all", tier): nll[key] += float(l[i][m].sum()); ntok[key] += int(m.sum())
    ppl = {k: round(math.exp(nll[k] / ntok[k]), 3) for k in nll}
    # 2. greedy generation, bucketed by prompt length
    eos, bos = tok.token_to_id("<eos>"), tok.token_to_id("<bos>")
    buckets = defaultdict(list)
    for i in gen_idx:
        prompt = f"### System:\n{SYSTEM}\n\n### User:\n{val[i]['question'].strip()}\n\n### Assistant:\n"
        ids = ([bos] if bos is not None else []) + tok.encode(prompt).ids
        buckets[len(ids)].append((i, ids))
    with torch.no_grad():
        for L, grp in buckets.items():
            for s in range(0, len(grp), 32):
                chunk = grp[s:s + 32]
                outs = generate_same_length(model, [c[1] for c in chunk], MAX_NEW, eos, 0.0, 1.0, torch.device("cpu"), False, None)
                for (i, _), g in zip(chunk, outs):
                    gens[i][name] = {"text": tok.decode(g).strip(), "eos": len(g) < MAX_NEW, "ntok": len(g)}
    sc = defaultdict(list)
    for i in gen_idx:
        g = gens[i][name]; ref = val[i]["chosen"]
        sc["f1"].append(f1(g["text"], ref)); sc["rougeL"].append(rougeL(g["text"], ref))
        sc["eos"].append(1.0 if g["eos"] else 0.0); sc["len"].append(g["ntok"]); sc["rep4"].append(rep4(g["text"]))
    results[name] = {"ref_ppl": ppl, **{k: round(sum(v) / len(v), 4) for k, v in sc.items()},
                     "params": model.count_parameters(), "sec": round(time.time() - t0)}
    print(name, json.dumps(results[name]), flush=True)
    del e, model

(OUT / f"results_{'_'.join(ONLY) if ONLY else 'all'}.json").write_text(json.dumps(results, indent=2))
(OUT / f"gen_{'_'.join(ONLY) if ONLY else 'all'}.jsonl").write_text("\n".join(json.dumps({"idx": i, "tier": val[i]["tier"], "question": val[i]["question"],
    "reference": val[i]["chosen"], "paper_id": val[i].get("paper_id"), **{k: v["text"] for k, v in gens[i].items()}}, ensure_ascii=False) for i in gen_idx))
print("tiers in held-out set:", {t: len(v) for t, v in by_tier.items()}, "| generated:", len(gen_idx))
