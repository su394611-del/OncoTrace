"""DPO (RLHF without a separate reward model) for MedSparse / OncoTrace, full-parameter.

  build-pairs  Prompts from the MIRIAD cancer-vaccine curriculum (training papers only).
               chosen   = the MIRIAD reference answer (grounded in a published paper)
               rejected = the SFT model's own sampled answer to the same question
               Rejected answers that already overlap the reference strongly are dropped,
               so every pair teaches "prefer the grounded answer over my own guess".
               Held-out MIRIAD papers (same paper-level split as SFT) give a validation set.

  train        DPO loss against a frozen copy of the SFT model (the reference policy),
               plus the MoE load-balancing/z losses and an optional NLL term on the chosen
               answer (RPO) so the model does not drift away from the reference answers.
               The router bias is updated after every optimizer step (v2/wrapped models).

Run from the project root (the folder holding qa_tester/ and MIRIAD_5_8M_Full_Parameter_SFT/):
  python dpo/dpo_medsparse.py build-pairs --model-dir models/pubmed_miriad_sft/best \
         --data-dir datasets/miriad-cancer-vaccine --out datasets/dpo_pairs
  python dpo/dpo_medsparse.py train --model-dir models/pubmed_miriad_sft/best \
         --pairs datasets/dpo_pairs --out models/oncotrace_dpo
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MIRIAD_5_8M_Full_Parameter_SFT"))

from full_sft_miriad import SYSTEM, paper_is_validation, save_model_only, tokenize_qa  # noqa: E402

# Share of each curriculum tier used as DPO prompts (cancer-vaccine core first).
TIER_FRACTION = {"cancer_vaccine": 1.0, "cancer_immunology": 1.0, "vaccinology": 0.3,
                 "oncology": 0.1, "replay": 0.03}
TIER_ORDER = ("cancer_vaccine", "cancer_immunology", "vaccinology", "oncology", "replay")


def log(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def amp_ctx(device, enabled):
    import torch
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def load_engine(model_dir, device):
    from qa_tester.engine import MedicalQAEngine, resolve_artifacts
    folder, cfg_src, tok_src, _ = resolve_artifacts(model_dir)
    engine = MedicalQAEngine.from_directory(folder, device=device)
    return engine, cfg_src, tok_src


def word_f1(a: str, b: str) -> float:
    ta, tb = a.lower().split(), b.lower().split()
    if not ta or not tb:
        return 0.0
    common, pool = 0, {}
    for w in tb:
        pool[w] = pool.get(w, 0) + 1
    for w in ta:
        if pool.get(w, 0) > 0:
            common += 1
            pool[w] -= 1
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


# ----------------------------------------------------------------------------- build-pairs
def read_rows(data_dir, seed):
    import pyarrow.parquet as pq
    files = sorted(Path(data_dir).glob("data/train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No data/train-*.parquet under {data_dir}")
    classify = None
    rows, seen, dupes = [], set(), 0
    for f in files:
        cols = [c for c in ("qa_id", "paper_id", "question", "answer", "tier", "paper_title", "specialty")
                if c in pq.ParquetFile(f).schema_arrow.names]
        for r in pq.read_table(f, columns=cols).to_pylist():
            if not r.get("tier"):
                if classify is None:
                    from build_cancer_vaccine_miriad import classify
                r["tier"] = classify(r)
            key = str(r.get("qa_id") or "") or (r.get("question") or "").strip()
            if key in seen:          # the curriculum repeats core tiers (training passes); keep one copy
                dupes += 1
                continue
            seen.add(key)
            rows.append(r)
    random.Random(seed).shuffle(rows)
    log(stage="rows", unique=len(rows), duplicates_removed=dupes)
    return rows


def sample_tokens(logits, temperature, top_p, generator):
    import torch
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True, dim=-1)
        drop = sp.cumsum(-1) - sp > top_p
        sp = sp.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def generate_same_length(model, prompts, max_new, eos, temperature, top_p, device, amp, generator):
    """Batched sampling for prompts of identical length (no padding, so no attention mask needed)."""
    import torch
    x = torch.tensor(prompts, dtype=torch.long, device=device)
    b, t = x.shape
    max_new = min(max_new, model.cfg.max_seq_len - t)
    with amp_ctx(device, amp):
        out = model(x, offset=0, use_cache=True)
    past, offset = out["past_key_values"], t
    logits = out["logits"][:, -1, :].float()
    gen = torch.full((b, max(max_new, 1)), eos, dtype=torch.long, device=device)
    done = torch.zeros(b, dtype=torch.bool, device=device)
    for i in range(max_new):
        nxt = sample_tokens(logits, temperature, top_p, generator)
        nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
        gen[:, i] = nxt
        done |= nxt == eos
        if bool(done.all()) or i + 1 == max_new:
            break
        with amp_ctx(device, amp):
            out = model(nxt[:, None], offset=offset, past_key_values=past, use_cache=True)
        past, offset = out["past_key_values"], offset + 1
        logits = out["logits"][:, -1, :].float()
    result = []
    for row in gen.tolist():
        result.append(row[:row.index(eos)] if eos in row else row)
    return result


def build_pairs(a):
    import torch
    torch.manual_seed(a.seed)
    engine, _, _ = load_engine(a.model_dir, a.device)
    model, tok, device = engine.model.eval(), engine.tokenizer, engine.device
    eos, bos = tok.token_to_id("<eos>"), tok.token_to_id("<bos>")
    rows = read_rows(a.data_dir, a.seed)

    rng = random.Random(a.seed)
    train, val = [], []
    for r in rows:
        q, ans = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
        if not q or not ans:
            continue
        if paper_is_validation(r, a.split_seed, a.val_percent):
            if len(val) < a.val_pairs and r["tier"] in ("cancer_vaccine", "cancer_immunology", "oncology"):
                val.append(r)
        elif rng.random() < TIER_FRACTION.get(r["tier"], 0.0):
            train.append(r)
    train.sort(key=lambda r: TIER_ORDER.index(r["tier"]) if r["tier"] in TIER_ORDER else 99)
    train = train[:a.max_pairs]
    log(stage="prompts", train=len(train), val=len(val),
        tiers={t: sum(r["tier"] == t for r in train) for t in TIER_ORDER})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    stats = {}
    for split, items in (("val", val), ("train", train)):
        buckets, unencodable = {}, 0
        for r in items:
            prompt = f"### System:\n{SYSTEM}\n\n### User:\n{r['question'].strip()}\n\n### Assistant:\n"
            try:
                ids = ([bos] if bos is not None else []) + tok.encode(prompt).ids
                tok.encode(r["answer"].strip())          # chosen must be encodable for training too
            except Exception:
                unencodable += 1
                continue
            if len(ids) <= a.seq_len // 2:
                buckets.setdefault(len(ids), []).append((ids, r))
        kept = dropped_overlap = dropped_short = done_n = 0
        t0 = time.time()
        total = sum(len(v) for v in buckets.values())
        with open(out / f"pairs_{split}.jsonl", "w", encoding="utf-8") as fh:
            for length in sorted(buckets):
                group = buckets[length]
                for s in range(0, len(group), a.gen_batch):
                    chunk = group[s:s + a.gen_batch]
                    outs = generate_same_length(model, [c[0] for c in chunk], a.max_new_tokens, eos,
                                                a.temperature, a.top_p, device, a.bf16, gen)
                    for (ids, r), g in zip(chunk, outs):
                        rejected = tok.decode(g).strip()
                        chosen = r["answer"].strip()
                        try:
                            tok.encode(rejected)
                        except Exception:
                            dropped_short += 1
                            continue
                        f1 = word_f1(rejected, chosen)
                        if len(g) < a.min_rejected_tokens or not rejected:
                            dropped_short += 1
                            continue
                        if f1 > a.max_overlap:
                            dropped_overlap += 1
                            continue
                        fh.write(json.dumps({"question": r["question"].strip(), "chosen": chosen,
                                             "rejected": rejected, "rejected_eos": len(g) < a.max_new_tokens,
                                             "tier": r["tier"], "qa_id": r.get("qa_id"),
                                             "paper_id": r.get("paper_id"), "overlap_f1": round(f1, 3)},
                                            ensure_ascii=False) + "\n")
                        kept += 1
                    done_n += len(chunk)
                    if done_n % (a.gen_batch * 20) < len(chunk) or done_n == total:
                        el = time.time() - t0
                        log(stage=f"generate-{split}", done=done_n, of=total, kept=kept,
                            eta_min=round(el / done_n * (total - done_n) / 60, 1))
        stats[split] = {"prompts": total, "pairs": kept, "dropped_overlap": dropped_overlap,
                        "dropped_short": dropped_short, "skipped_unencodable": unencodable}
    stats["settings"] = {k: v for k, v in vars(a).items() if k != "func"}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log(stage="done", **{k: v for k, v in stats.items() if k != "settings"})


# ----------------------------------------------------------------------------- train
def load_pairs(path, tok, seq_len, limit=0, drop_unfinished=True, mask_rejected_eos=True):
    eos = tok.token_to_id("<eos>")
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = json.loads(line)
            if drop_unfinished and p.get("rejected_eos") is False:
                continue                     # truncated sample: its appended <eos> is artificial
            try:
                c = tokenize_qa(tok, p["question"], p["chosen"], seq_len)
                r = tokenize_qa(tok, p["question"], p["rejected"], seq_len)
            except Exception:
                c = r = None
            if c is None or r is None:
                continue
            ry = r[1].clone()
            if mask_rejected_eos and eos is not None:
                ry[ry == eos] = -100         # DPO must not learn "stopping is bad" from rejected answers
            items.append((c[0], c[1], r[0], ry))
            if limit and len(items) >= limit:
                break
    return items


def collate(batch, device):
    import torch
    seqs = [(b[0], b[1]) for b in batch] + [(b[2], b[3]) for b in batch]   # chosen first, then rejected
    t = max(x.numel() for x, _ in seqs)
    X = torch.zeros(len(seqs), t, dtype=torch.long)
    Y = torch.full((len(seqs), t), -100, dtype=torch.long)
    for i, (x, y) in enumerate(seqs):
        X[i, :x.numel()] = x          # right padding is safe: causal attention never looks ahead
        Y[i, :y.numel()] = y
    return X.to(device, non_blocking=True), Y.to(device, non_blocking=True)


def seq_logps(model, X, Y, device, amp):
    import torch.nn.functional as F
    with amp_ctx(device, amp):
        out = model(X)
    logits = out["logits"].float()
    nll = F.cross_entropy(logits.view(-1, logits.size(-1)), Y.view(-1), ignore_index=-100,
                          reduction="none").view(Y.shape)
    ntok = (Y != -100).sum(1).clamp(min=1)
    return -nll.sum(1), ntok, out


def dpo_terms(pol, ref, ntok, beta):
    import torch.nn.functional as F
    n = pol.shape[0] // 2
    pc, pr, rc, rr = pol[:n], pol[n:], ref[:n], ref[n:]
    margin = (pc - rc) - (pr - rr)
    loss = -F.logsigmoid(beta * margin)
    return loss, margin, (pc - rc).detach(), (pr - rr).detach(), ntok[:n]


def evaluate(model, ref_lp, data, a, device):
    import torch
    model.eval()
    tot = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "chosen_nll": 0.0, "n": 0}
    with torch.no_grad():
        for s in range(0, len(data), a.batch_pairs):
            X, Y = collate(data[s:s + a.batch_pairs], device)
            pol, ntok, _ = seq_logps(model, X, Y, device, a.bf16)
            n = pol.shape[0] // 2
            r = ref_lp[s:s + n]
            refcat = torch.cat([r[:, 0], r[:, 1]]).to(device)
            loss, margin, _, _, nt = dpo_terms(pol, refcat, ntok, a.beta)
            tot["loss"] += float(loss.sum())
            tot["acc"] += float((margin > 0).float().sum())
            tot["margin"] += float(margin.sum())
            tot["chosen_nll"] += float((-pol[:n] / nt).sum())
            tot["n"] += n
    model.train()
    n = max(tot.pop("n"), 1)
    return {k: round(v / n, 5) for k, v in tot.items()}


def _toks(s):
    return s.lower().replace(".", " ").replace(",", " ").split()


def _f1(a, b):
    from collections import Counter
    a, b = _toks(a), _toks(b)
    if not a or not b:
        return 0.0
    c = sum((Counter(a) & Counter(b)).values())
    if c == 0:
        return 0.0
    p, r = c / len(a), c / len(b)
    return 2 * p * r / (p + r)


def _rep4(s):
    t = _toks(s)
    g = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return 0.0 if not g else 1 - len(set(g)) / len(g)


def gen_quality(model, tok, items, a, device):
    """Greedy answers to held-out questions, scored against the published reference answer."""
    import torch
    eos, bos = tok.token_to_id("<eos>"), tok.token_to_id("<bos>")
    buckets = {}
    for q, ref in items:
        prompt = f"### System:\n{SYSTEM}\n\n### User:\n{q}\n\n### Assistant:\n"
        try:
            ids = ([bos] if bos is not None else []) + tok.encode(prompt).ids
        except Exception:
            continue
        buckets.setdefault(len(ids), []).append((ids, ref))
    was_training = model.training
    model.eval()
    f1s, eoss, reps, lens = [], [], [], []
    with torch.no_grad():
        for grp in buckets.values():
            for s in range(0, len(grp), 64):
                chunk = grp[s:s + 64]
                outs = generate_same_length(model, [c[0] for c in chunk], a.gen_max_new, eos, 0.0, 1.0,
                                            device, a.bf16, None)
                for (_, ref), g in zip(chunk, outs):
                    text = tok.decode(g).strip()
                    f1s.append(_f1(text, ref)); eoss.append(float(len(g) < a.gen_max_new))
                    reps.append(_rep4(text)); lens.append(len(g))
    if was_training:
        model.train()
    n = max(len(f1s), 1)
    return {"gen_f1": round(sum(f1s) / n, 4), "gen_eos": round(sum(eoss) / n, 4),
            "gen_rep4": round(sum(reps) / n, 4), "gen_len": round(sum(lens) / n, 1), "gen_n": len(f1s)}


def reference_logps(ref, data, a, device):
    """Reference log-probs are fixed, so compute them once and free the reference model."""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(data), a.batch_pairs):
            X, Y = collate(data[s:s + a.batch_pairs], device)
            lp, _, _ = seq_logps(ref, X, Y, device, a.bf16)
            n = lp.shape[0] // 2
            out.append(torch.stack([lp[:n], lp[n:]], 1).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 2)


def train(a):
    import torch
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    engine, cfg_src, tok_src = load_engine(a.model_dir, a.device)
    model, tok, device = engine.model, engine.tokenizer, engine.device
    pairs_dir = Path(a.pairs)
    tr = load_pairs(pairs_dir / "pairs_train.jsonl", tok, a.seq_len, a.limit, drop_unfinished=not a.keep_unfinished)
    va = load_pairs(pairs_dir / "pairs_val.jsonl", tok, a.seq_len, drop_unfinished=False)
    gen_items = []
    with open(pairs_dir / "pairs_val.jsonl", encoding="utf-8") as fh:
        for line in fh:
            p = json.loads(line)
            gen_items.append((p["question"].strip(), p["chosen"].strip()))
    gen_items = random.Random(7).sample(gen_items, min(a.gen_eval, len(gen_items))) if a.gen_eval else []
    if not tr:
        raise SystemExit("no training pairs (run build-pairs first)")
    log(stage="data", train_pairs=len(tr), val_pairs=len(va))

    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    t0 = time.time()
    ref_tr = reference_logps(ref, tr, a, device)
    ref_va = reference_logps(ref, va, a, device)
    del ref
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log(stage="reference-logps", seconds=round(time.time() - t0, 1))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(tr) / a.batch_pairs)
    total = steps_per_epoch * a.epochs
    warm = min(a.warmup_steps, max(1, total // 10))

    def lr_at(step):
        if step < warm:
            return a.lr * (step + 1) / warm
        prog = (step - warm) / max(1, total - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    base = evaluate(model, ref_va, va, a, device) if va else {}
    if gen_items:
        base.update(gen_quality(model, tok, gen_items, a, device))
    log(stage="eval", step=0, **base)
    best = base.get("loss", float("inf"))
    best_gen = base.get("gen_f1", -1.0)

    def acceptable(res):
        # an answer-quality checkpoint must stop and stay non-repetitive at least as well as the start model
        return (res.get("gen_eos", 1) >= base.get("gen_eos", 0) - a.eos_tolerance and
                res.get("gen_rep4", 0) <= base.get("gen_rep4", 1) + a.rep_tolerance)

    save_model_only(model, tok_src, cfg_src, out / "best")      # start model = safe fallback
    hist = [{"step": 0, **base}]
    step, start, deadline = 0, time.time(), time.time() + a.max_hours * 3600
    has_bias = hasattr(model, "update_router_biases")
    order = list(range(len(tr)))
    for epoch in range(a.epochs):
        random.Random(a.seed + epoch).shuffle(order)
        for s in range(0, len(order), a.batch_pairs):
            idx = order[s:s + a.batch_pairs]
            X, Y = collate([tr[i] for i in idx], device)
            pol, ntok, outp = seq_logps(model, X, Y, device, a.bf16)
            r = ref_tr[idx]
            refcat = torch.cat([r[:, 0], r[:, 1]]).to(device)
            loss_dpo, margin, cr, rr, nt = dpo_terms(pol, refcat, ntok, a.beta)
            n = len(idx)
            loss = loss_dpo.mean()
            if a.sft_alpha > 0:
                loss = loss + a.sft_alpha * (-pol[:n] / nt).mean()
            cfg = model.cfg
            loss = loss + cfg.aux_loss_coef * outp["aux_loss"].float()
            if getattr(cfg, "router_z_loss_coef", 0) > 0:
                loss = loss + cfg.router_z_loss_coef * outp["router_z_loss"].float()
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step()
            if has_bias:
                model.update_router_biases()
            step += 1
            if step % a.log_every == 0 or step == 1:
                log(step=step, total=total, epoch=epoch, loss=round(float(loss), 4),
                    dpo=round(float(loss_dpo.mean()), 4), acc=round(float((margin > 0).float().mean()), 3),
                    margin=round(float(margin.mean()), 3), chosen_reward=round(float(a.beta * cr.mean()), 4),
                    rejected_reward=round(float(a.beta * rr.mean()), 4), grad_norm=round(float(gn), 3),
                    lr=f"{lr_at(step):.2e}", elapsed_min=round((time.time() - start) / 60, 1))
            last_step = step == total or time.time() > deadline
            if va and (step % a.eval_every == 0 or last_step):
                res = evaluate(model, ref_va, va, a, device)
                if gen_items:
                    res.update(gen_quality(model, tok, gen_items, a, device))
                if a.select == "gen" and gen_items:
                    improved = acceptable(res) and res["gen_f1"] > best_gen + 1e-4
                else:
                    improved = res["loss"] < best - 1e-4
                hist.append({"step": step, **res})
                log(stage="eval", step=step, best=improved, acceptable=acceptable(res) if gen_items else None, **res)
                if improved:
                    best, best_gen = res["loss"], res.get("gen_f1", best_gen)
                    save_model_only(model, tok_src, cfg_src, out / "best")
                    (out / "best" / "dpo_eval.json").write_text(json.dumps({"step": step, **res}, indent=2))
            if step % a.save_every == 0 or last_step:
                save_model_only(model, tok_src, cfg_src, out / "last")
            if time.time() > deadline:
                log(stage="deadline", step=step)
                break
        if time.time() > deadline:
            break
    summary = {"steps": step, "best_val_loss": best, "best_gen_f1": best_gen, "baseline": base, "history": hist,
               "settings": {k: v for k, v in vars(a).items() if k != "func"}}
    (out / "dpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(stage="done", steps=step, best_val_loss=best, best_gen_f1=best_gen,
        start_gen_f1=base.get("gen_f1"), out=str(out))


# ----------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-pairs", help="make chosen/rejected pairs with the SFT model")
    b.add_argument("--model-dir", required=True, help="SFT checkpoint (e.g. models/pubmed_miriad_sft/best)")
    b.add_argument("--data-dir", required=True, help="MIRIAD curriculum (data/train-*.parquet)")
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    b.add_argument("--max-pairs", type=int, default=60000)
    b.add_argument("--val-pairs", type=int, default=1000)
    b.add_argument("--val-percent", type=float, default=2.0, help="same paper-level split as SFT")
    b.add_argument("--split-seed", type=int, default=42, help="same split seed as SFT")
    b.add_argument("--seq-len", type=int, default=512)
    b.add_argument("--max-new-tokens", type=int, default=192)
    b.add_argument("--temperature", type=float, default=0.9)
    b.add_argument("--top-p", type=float, default=0.95)
    b.add_argument("--gen-batch", type=int, default=256)
    b.add_argument("--max-overlap", type=float, default=0.5, help="drop rejected answers this close to the reference")
    b.add_argument("--min-rejected-tokens", type=int, default=8)
    b.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    b.add_argument("--seed", type=int, default=1234)
    b.set_defaults(func=build_pairs)

    t = sub.add_parser("train", help="DPO full-parameter training")
    t.add_argument("--model-dir", required=True, help="SFT checkpoint = starting policy and reference")
    t.add_argument("--pairs", required=True, help="build-pairs output folder")
    t.add_argument("--out", required=True)
    t.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    t.add_argument("--seq-len", type=int, default=512)
    t.add_argument("--beta", type=float, default=0.3)
    t.add_argument("--lr", type=float, default=1e-6)
    t.add_argument("--sft-alpha", type=float, default=1.0, help="NLL weight on chosen answers (RPO); 0 = plain DPO")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--batch-pairs", type=int, default=32)
    t.add_argument("--warmup-steps", type=int, default=100)
    t.add_argument("--weight-decay", type=float, default=0.0)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--eval-every", type=int, default=200)
    t.add_argument("--save-every", type=int, default=500)
    t.add_argument("--log-every", type=int, default=20)
    t.add_argument("--max-hours", type=float, default=6.0)
    t.add_argument("--limit", type=int, default=0, help="use only the first N training pairs (smoke test)")
    t.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--seed", type=int, default=1234)
    t.add_argument("--keep-unfinished", action="store_true",
                   help="also train on rejected answers that hit the length limit (default: drop them)")
    t.add_argument("--select", choices=["gen", "loss"], default="gen",
                   help="gen = keep the checkpoint with the best answer F1 that still stops and does not repeat")
    t.add_argument("--gen-eval", type=int, default=200, help="held-out questions answered at every evaluation")
    t.add_argument("--gen-max-new", type=int, default=160)
    t.add_argument("--eos-tolerance", type=float, default=0.05)
    t.add_argument("--rep-tolerance", type=float, default=0.03)
    t.set_defaults(func=train)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
