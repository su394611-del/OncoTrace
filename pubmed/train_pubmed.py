"""Continued pre-training of the wrapped MIRIAD MedSparse model on MedRAG/PubMed, on 8 TPU chips or 1-8 GPUs.

Full-parameter (no LoRA). The model is the MIRIAD-trained 38.8M checkpoint wrapped with the
`pubmed` preset (GQA 6q/2kv + hybrid sliding-window/global attention with sinks + 16
fine-grained routed experts top-8 + 1 shared expert, 4k context), exact at init.

Parallelism (data-parallel, one replica per device; every replica draws its own random
packed windows, so no two devices see the same data stream):
  --device tpu              one process per TPU chip (v5e-8 / v6e-8 = 8), torch_xla collectives
  --device cuda             --num-devices N spawns N GPU processes itself (DDP over NCCL);
                            torchrun --nproc_per_node=N also works
  --device cpu              --num-devices N for N gloo processes (testing)

MoE: always sparse. TPU routes top-k tokens into fixed-size expert buffers ("capacity"
dispatch, static shapes); GPU/CPU use sort-based dispatch. Router training: a router
warm-up stage (only MoE gates learn), then full-parameter training (router_training.py).
Router balance comes from the DeepSeek-V3 bias (all-reduced over replicas) + z-loss.

Data (pubmed/prepare_pubmed.py output): packed windows of --seq-len tokens drawn from
tiers with weights = tier tokens x multiplier (default oncology upsampled:
cancer_vaccine x4, cancer_immunology x3, oncology x2, vaccinology x2, general x1).

Forgetting guard: every --qa-every steps the batch is MIRIAD Q&A (cancer-vaccine curriculum,
completion-only loss). Evaluations report PubMed CE per tier and MIRIAD Q&A CE; the best
checkpoint is the lowest --select metric among evaluations whose Q&A CE stays within
--qa-tolerance of the step-0 baseline.

Time budget: speed is measured on every replica after compilation, the slowest wins, and
the step count is fitted into --max-hours (training + evals + export). --resume <out>/last.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import shutil
import os
import socket
import sys
import time
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SFT = ROOT / "MIRIAD_5_8M_Full_Parameter_SFT"
sys.path.insert(0, str(SFT))
import router_training as rtrain  # noqa: E402
import tpu_train_cancer_vaccine as cv  # noqa: E402

TIERS = ("cancer_vaccine", "cancer_immunology", "oncology", "vaccinology", "general")
ONCOLOGY_TIERS = ("cancer_vaccine", "cancer_immunology", "oncology")
DEFAULT_MULT = {"cancer_vaccine": 4.0, "cancer_immunology": 3.0, "oncology": 2.0, "vaccinology": 2.0, "general": 1.0}


# ----------------------------------------------------------------------------- token streams
class TierStream:
    """Concatenation of a tier's uint16 .bin files, read across file boundaries."""

    def __init__(self, files):
        self.files = [str(f) for f in files]
        sizes = [os.path.getsize(f) // 2 for f in self.files]
        self.cum = [0]
        for n in sizes:
            self.cum.append(self.cum[-1] + n)
        self._maps = {}

    @property
    def tokens(self) -> int:
        return self.cum[-1]

    def _map(self, i):
        import numpy as np
        m = self._maps.get(i)
        if m is None:
            m = self._maps[i] = np.memmap(self.files[i], dtype=np.uint16, mode="r")
        return m

    def read(self, start: int, n: int):
        import numpy as np
        out = np.empty(n, dtype=np.int64)
        filled = 0
        i = bisect.bisect_right(self.cum, start) - 1
        while filled < n:
            off = start + filled - self.cum[i]
            take = min(n - filled, self.cum[i + 1] - self.cum[i] - off)
            out[filled:filled + take] = self._map(i)[off:off + take]
            filled += take
            i += 1
        return out

    def __getstate__(self):                      # DataLoader workers re-open their own memmaps
        d = dict(self.__dict__)
        d["_maps"] = {}
        return d


def tier_streams(tokens_dir: Path, split: str) -> dict:
    out = {}
    for t in TIERS:
        files = sorted((tokens_dir / split / t).glob("*.bin"))
        if files:
            s = TierStream(files)
            if s.tokens:
                out[t] = s
    return out


def tier_weights(streams: dict, mult: dict) -> dict:
    raw = {t: s.tokens * mult.get(t, 1.0) for t, s in streams.items()}
    z = sum(raw.values())
    return {t: v / z for t, v in raw.items()}


class PackedWindows(IterableDataset):
    """Endless random packed windows (documents are <eos>-separated) for one replica."""

    def __init__(self, streams, weights, seq_len, rank, seed, start_step):
        self.streams, self.seq_len = streams, seq_len
        self.tiers = [t for t in TIERS if t in weights and streams[t].tokens >= seq_len + 1]
        w = [weights[t] for t in self.tiers]
        self.p = [x / sum(w) for x in w]
        self.rank, self.seed, self.start_step = rank, seed, start_step

    def __iter__(self):
        import numpy as np
        import torch
        info = get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, self.rank, wid, self.start_step])
        n = self.seq_len + 1
        while True:
            t = self.tiers[rng.choice(len(self.tiers), p=self.p)]
            s = self.streams[t]
            w = s.read(int(rng.integers(0, s.tokens - n + 1)), n)
            yield torch.from_numpy(w[:-1].copy()), torch.from_numpy(w[1:].copy())


def validation_windows(tokens_dir: Path, seq_len: int, per_tier: int) -> dict:
    """Fixed, evenly spaced windows from every held-out tier (same on every replica)."""
    import torch
    out = {}
    for t, s in tier_streams(tokens_dir, "val").items():
        n_fit = (s.tokens - 1) // seq_len
        k = min(per_tier, n_fit)
        if k <= 0:
            continue
        stride = n_fit // k
        rows = [s.read(i * stride * seq_len, seq_len + 1) for i in range(k)]
        import numpy as np
        arr = torch.from_numpy(np.stack(rows))
        x, y = arr[:, :-1].contiguous(), arr[:, 1:].contiguous()
        out[t] = (x, y)
    return out


class Endless:
    """Re-creates a finite loader forever (MIRIAD Q&A replay)."""

    def __init__(self, make_loader):
        self.make_loader = make_loader

    def __iter__(self):
        while True:
            yield from self.make_loader()


# ----------------------------------------------------------------------------- evaluation
def eval_sums(model, rt, val: dict, eval_batch: int, bf16: bool) -> dict:
    """{tier: (nll_sum, token_count)} summed over replicas."""
    import torch
    import torch.nn.functional as F
    model.eval()
    sums = {}
    with torch.no_grad():
        for tier, (X, Y) in val.items():
            if not len(X):
                continue
            group = rt.world * eval_batch
            padding = (-len(X)) % group
            if padding:
                X = torch.cat((X, X[:1].expand(padding, -1)))
                Y = torch.cat((Y, Y.new_full((padding, Y.shape[1]), -100)))
            Xr, Yr = X[rt.rank::rt.world], Y[rt.rank::rt.world]
            nll = torch.zeros((), device=rt.device)
            cnt = torch.zeros((), device=rt.device)
            for s in range(0, Xr.shape[0], eval_batch):
                x, y = Xr[s:s + eval_batch].to(rt.device), Yr[s:s + eval_batch].to(rt.device)
                with rt.autocast(bf16):
                    logits = model(x)["logits"]
                nll = nll + F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                                            ignore_index=-100, reduction="sum")
                cnt = cnt + (y != -100).sum().float()
            sums[tier] = (rt.all_sum(nll), rt.all_sum(cnt))
    rt.sync()
    model.train()
    return {t: (float(a.cpu()), float(b.cpu())) for t, (a, b) in sums.items()}


def _ce(sums: dict, tiers) -> float:
    a = sum(sums[t][0] for t in tiers if t in sums)
    b = sum(sums[t][1] for t in tiers if t in sums)
    return round(a / b, 5) if b else None


def resolve_resume(folder):
    previous = folder.with_name("last.previous")
    if folder.name == "last" and not folder.exists() and previous.is_dir():
        return previous
    return folder


def publish_last(staged, last):
    """Keep a complete fallback across the two directory renames on Windows."""
    previous = last.with_name("last.previous")
    if last.exists():
        if previous.exists():
            shutil.rmtree(previous)
        last.rename(previous)
    staged.rename(last)
    if previous.exists():
        shutil.rmtree(previous)


# ----------------------------------------------------------------------------- training
def train(index, a):
    import torch
    from torch.utils.data import DataLoader

    rt = cv.Runtime(a.device)
    torch.manual_seed(a.seed + rt.rank)
    t_start = time.time()
    budget = a.max_hours * 3600 - a.reserve_minutes * 60
    out, tokens_dir = Path(a.out), Path(a.tokens_dir)
    tok_path = Path(a.model_dir) / "tokenizer.json"
    resume = resolve_resume(Path(a.resume)) if a.resume else None
    src = resume if resume else Path(a.model_dir)
    dispatch = "capacity" if a.device == "tpu" else "sparse"
    core = cv.load_model(ROOT, src, dispatch, a.capacity_factor).to(rt.device).train()
    if a.seq_len > core.cfg.max_seq_len:
        raise SystemExit(f"--seq-len {a.seq_len} > model max_seq_len {core.cfg.max_seq_len}")
    model = rt.wrap_model(core)
    opt = rtrain.build_optimizer(core, a.lr, a.weight_decay)
    state = {"step": 0, "total_steps": None, "tokens_seen": 0, "best": None, "qa_baseline": None, "evals": []}
    if resume:
        opt.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu", weights_only=True))
        state.update(json.loads((resume / "trainer_state.json").read_text(encoding="utf-8")))
        rt.print(f"[resume] step {state['step']}")

    streams = tier_streams(tokens_dir, "train")
    if not streams:
        raise SystemExit(f"no token files in {tokens_dir / 'train'} (run prepare_pubmed.py)")
    mult = dict(DEFAULT_MULT)
    for item in a.tier_mult or []:
        k, v = item.split("=")
        mult[k] = float(v)
    weights = tier_weights(streams, mult)
    train_tokens = sum(s.tokens for s in streams.values())
    tokens_per_step = a.per_device_batch * a.seq_len * rt.world
    planned = a.max_steps or max(1, int(train_tokens * a.epochs / tokens_per_step))
    total = a.max_steps or state["total_steps"] or planned
    first_step = state["step"]

    qa_files = cv.shard_files(Path(a.qa_data_dir)) if a.qa_data_dir else []
    rt.print(json.dumps({"stage": "pubmed-continued-pretraining", "device": a.device, "replicas": rt.world,
                         "per_device_batch": a.per_device_batch, "seq_len": a.seq_len,
                         "tokens_per_step": tokens_per_step, "train_tokens": train_tokens,
                         "tier_tokens": {t: s.tokens for t, s in streams.items()},
                         "tier_sampling": {t: round(w, 4) for t, w in weights.items()},
                         "planned_steps": planned, "parameters": core.count_parameters(),
                         "active_parameters": core.active_parameter_estimate(),
                         "experts": core.cfg.num_experts, "top_k": core.cfg.top_k,
                         "shared_experts": core.cfg.num_shared_experts, "moe_dispatch": dispatch,
                         "router_only_steps": rtrain.router_stage_steps(a.router_only_steps, total),
                         "qa_replay_every": a.qa_every if qa_files else 0, "lora": False,
                         "max_hours": a.max_hours}))

    pub_val = validation_windows(tokens_dir, a.seq_len, a.val_windows)
    qa_val = cv.collect_validation(qa_files, tok_path, a.qa_seq_len, a.qa_val_per_tier) if qa_files else {}
    rt.print("[validation] " + json.dumps({"pubmed": {t: int(v[0].shape[0]) for t, v in pub_val.items()},
                                           "miriad_qa": {t: int(v[0].shape[0]) for t, v in qa_val.items()}}))

    pub_loader = DataLoader(PackedWindows(streams, weights, a.seq_len, rt.rank, a.seed, first_step),
                            batch_size=a.per_device_batch, num_workers=a.num_workers,
                            prefetch_factor=4 if a.num_workers else None)
    pub_iter = iter(rt.wrap_loader(pub_loader))
    qa_iter = None
    if qa_files:

        def make_qa_loader(epoch=[0]):
            epoch[0] += 1
            ds = cv.CurriculumShard(qa_files, tok_path, a.qa_seq_len, rt.rank, rt.world, a.seed, epoch[0] + first_step,
                       a.shuffle_buffer)
            return DataLoader(ds, batch_size=a.qa_batch, num_workers=min(2, a.num_workers), drop_last=True,
                              prefetch_factor=4 if a.num_workers else None)
        qa_iter = iter(rt.wrap_loader(Endless(make_qa_loader)))
    reduce_fn = rt.all_sum if a.device == "tpu" else None

    def checkpoint(kind, metrics=None):
        rt.sync()
        folder = out / ("last.staging" if kind == "last" else kind)
        if rt.master:
            extra = dict(state, saved_at_step=state["step"], metrics=metrics or {},
                         elapsed_min=round((time.time() - t_start) / 60, 1),
                         stage="pubmed-continued-pretraining", tier_sampling=weights)
            cv.export(core, folder, tok_path, extra)
        rt.barrier(f"exported-{kind}-{state['step']}")
        if kind == "last":
            rt.save_optimizer(opt, folder / "optimizer.pt")
            rt.barrier(f"optimizer-written-{state['step']}")
            if rt.master:
                publish_last(folder, out / "last")
        rt.print(f"[saved] {out / kind} (step {state['step']})")
        rt.barrier(f"ckpt-{kind}-{state['step']}")

    def run_eval():
        ps = eval_sums(model, rt, pub_val, a.eval_batch, a.bf16)
        res = {"step": state["step"], "tokens_seen": state["tokens_seen"],
               "pubmed_ce": _ce(ps, TIERS), "oncology_ce": _ce(ps, ONCOLOGY_TIERS),
               "cancer_vaccine_ce": _ce(ps, ("cancer_vaccine", "cancer_immunology")),
               "tiers": {t: _ce(ps, (t,)) for t in ps}}
        ok = True
        if qa_files:
            qs = eval_sums(model, rt, qa_val, a.eval_batch, a.bf16)
            res["qa"] = {t: _ce(qs, (t,)) for t in qs}
            res["qa_ce"] = _ce(qs, tuple(qs))
            qa_ce = res["qa_ce"]
            ok = qa_ce is not None and math.isfinite(qa_ce)
            if ok and state["qa_baseline"] is None:
                state["qa_baseline"] = res["qa_ce"]
            ok = ok and qa_ce <= state["qa_baseline"] * (1 + a.qa_tolerance)
            res["qa_within_tolerance"] = ok
        state["evals"].append(res)
        metric = res[a.select] if res[a.select] is not None else res["pubmed_ce"]
        improved = ok and metric is not None and math.isfinite(metric) and (state["best"] is None or metric < state["best"] - 1e-4)
        rt.print("[validation] " + json.dumps(res) + ("  *best*" if improved else ""))
        if improved:
            state["best"] = metric
            checkpoint("best", res)
        return improved

    if state["step"] == 0 and not a.skip_initial_eval:
        run_eval()                                   # baseline = wrapped MIRIAD model (exact)

    measured, bad_evals, stop, t_measure = False, 0, False, None
    while state["step"] < total and not stop:
        step0 = state["step"]
        # Q&A batches sit mid-cycle so that logged steps (multiples of --log-every) show PubMed batches
        is_qa = qa_iter is not None and a.qa_every > 0 and step0 % a.qa_every == a.qa_every // 2
        x, y = next(qa_iter if is_qa else pub_iter)
        if a.device != "tpu":
            x, y = x.to(rt.device, non_blocking=True), y.to(rt.device, non_blocking=True)
        stage, lr = rtrain.set_learning_rates(
            opt, step0, total, peak=a.lr, warmup=a.warmup_steps, min_ratio=a.min_lr_ratio,
            router_only_steps=a.router_only_steps, router_lr_mult=a.router_lr_mult,
            router_lr_mult_after=a.router_lr_mult_after)
        opt.zero_grad(set_to_none=True)
        with rt.autocast(a.bf16):
            outp = model(x, labels=y)
        rt.backward(outp["loss"])
        rt.reduce_and_step(opt, model.parameters(), a.grad_clip)
        log_now = (step0 + 1) % a.log_every == 0 or step0 == 0
        rstats = rtrain.router_stats(core) if log_now else None
        core.update_router_biases(reduce_fn=reduce_fn)
        state["step"] += 1
        state["tokens_seen"] += (a.qa_batch * a.qa_seq_len if is_qa else a.per_device_batch * a.seq_len) * rt.world
        step = state["step"]

        if log_now:
            ce, aux, z = outp["ce_loss"].detach(), outp["aux_loss"].detach(), outp["router_z_loss"].detach()

            def _log(ce=ce, aux=aux, z=z, step=step, lr=lr, stage=stage, rstats=rstats, is_qa=is_qa,
                     seen=state["tokens_seen"]):
                el = time.time() - t_start
                rt.print(json.dumps({"step": step, "total": total, "stage": stage,
                                     "batch": "miriad_qa" if is_qa else "pubmed",
                                     "train_ce": round(float(ce), 4), "aux": round(float(aux), 4),
                                     "z": round(float(z), 3), "lr": round(lr, 8), "tokens_seen": seen,
                                     "router": rtrain.stats_to_json(rstats or {}),
                                     "elapsed_min": round(el / 60, 1)}))
            if a.device == "tpu":
                rt.xm.add_step_closure(_log)
            elif rt.master:
                _log()

        ran = step - first_step
        if not measured and ran == a.measure_start:
            rt.sync()
            t_measure = time.time()
        if not measured and t_measure is not None and ran == a.measure_start + a.measure_steps:
            rt.sync()
            sec = rt.agree_max("sec_per_step", (time.time() - t_measure) / a.measure_steps)
            elapsed = rt.agree_max("elapsed", time.time() - t_start)
            n_evals = max(1, (total - step) // max(1, a.eval_every))
            fit = step + int(max(0.0, budget - elapsed - n_evals * a.eval_seconds_estimate) / max(sec, 1e-6))
            total = max(step + 1, min(total, fit))
            state["total_steps"] = total
            measured = True
            rt.print(json.dumps({"measured_sec_per_step": round(sec, 4),
                                 "tokens_per_sec": int(tokens_per_step / max(sec, 1e-6)),
                                 "planned_steps": planned, "steps_fitting_budget": fit, "total_steps": total,
                                 "train_tokens_covered": round(total * tokens_per_step / train_tokens, 3),
                                 "router_only_steps": rtrain.router_stage_steps(a.router_only_steps, total)}))

        if step % a.eval_every == 0 or step >= total:
            bad_evals = 0 if run_eval() else bad_evals + 1
            if a.patience and bad_evals >= a.patience:
                rt.print(f"[early-stop] no improvement for {bad_evals} evaluations")
                stop = True
        if a.save_every and step % a.save_every == 0:
            checkpoint("last")
        if step % a.log_every == 0:
            if rt.agree_max("deadline", float(time.time() - t_start > a.max_hours * 3600 - 300)):
                rt.print("[deadline] stopping 5 minutes before --max-hours")
                stop = True

    if state["evals"] and state["evals"][-1]["step"] != state["step"]:
        run_eval()
    if not (a.save_every and state["step"] % a.save_every == 0):
        checkpoint("last")
    if rt.master:
        summary = {"steps": state["step"], "tokens_seen": state["tokens_seen"], "select": a.select,
                   "best": state["best"], "baseline": state["evals"][0] if state["evals"] else None,
                   "final": state["evals"][-1] if state["evals"] else None,
                   "elapsed_min": round((time.time() - t_start) / 60, 1), "replicas": rt.world, "lora": False}
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[done] " + json.dumps(summary), flush=True)
    rt.close()


# ----------------------------------------------------------------------------- launch
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawned(local_rank, a, world, port):
    os.environ.update(RANK=str(local_rank), LOCAL_RANK=str(local_rank), WORLD_SIZE=str(world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    train(local_rank, a)


def build_wrapped_model(a) -> Path:
    """--wrap-from: wrap the MIRIAD checkpoint with the PubMed preset (or --spec) once, before launch."""
    sys.path.insert(0, str(ROOT))
    from qa_tester.medsparse_wrapper import MedSparseGQASlidingMoEWrapper, load_base
    dst = Path(a.out) / "init_wrapped"
    if (dst / "model.safetensors").is_file():
        return dst
    import torch
    base = load_base(a.wrap_from)
    w = MedSparseGQASlidingMoEWrapper.from_spec(base, a.spec or "pubmed")
    torch.manual_seed(0)
    ids = torch.randint(0, base.cfg.vocab_size, (2, 192))
    diff = w.max_logit_difference(base, ids)
    w.source = str(a.wrap_from)
    w.save_pretrained(dst, tokenizer_src=a.wrap_from)
    print(json.dumps({"wrapped": str(dst), "parameters": w.count_parameters(),
                      "function_preserving": w.function_preserving, "max_abs_logit_diff": diff}), flush=True)
    return dst


def get_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--model-dir", help="wrapped model (medsparse_wrapper build --preset pubmed)")
    m.add_argument("--wrap-from", help="MIRIAD checkpoint: wrap with --spec/pubmed preset into <out>/init_wrapped")
    p.add_argument("--spec", default=None, help="wrapper spec JSON for --wrap-from (default: pubmed preset)")
    p.add_argument("--tokens-dir", required=True, help="prepare_pubmed.py output")
    p.add_argument("--qa-data-dir", default="", help="MIRIAD curriculum (build_cancer_vaccine_miriad.py) for replay")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--device", choices=["tpu", "cuda", "cpu"], default="tpu")
    p.add_argument("--num-devices", type=int, default=0,
                   help="cuda/cpu: processes to spawn (0 = all visible GPUs / 1 CPU); tpu uses every chip")
    p.add_argument("--capacity-factor", type=float, default=1.5,
                   help="TPU sparse MoE: slots per expert = factor x tokens x top_k / experts (drops logged)")
    p.add_argument("--max-hours", type=float, default=2.5)
    p.add_argument("--reserve-minutes", type=float, default=10)
    p.add_argument("--epochs", type=float, default=1.0, help="upper bound in passes over train tokens")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--per-device-batch", type=int, default=16, help="x 8 devices x 1024 = 131k tokens/step")
    p.add_argument("--tier-mult", nargs="*", default=None, metavar="TIER=X",
                   help="sampling multipliers, e.g. cancer_vaccine=6 general=0.5")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--router-only-steps", type=int, default=500,
                   help="router warm-up stage (only MoE gates learn); capped at 1/4 of the run; 0 = off")
    p.add_argument("--router-lr-mult", type=float, default=5.0)
    p.add_argument("--router-lr-mult-after", type=float, default=1.0)
    p.add_argument("--qa-every", type=int, default=5, help="every Nth step is a MIRIAD Q&A batch; 0 = off")
    p.add_argument("--qa-batch", type=int, default=32)
    p.add_argument("--qa-seq-len", type=int, default=256)
    p.add_argument("--qa-val-per-tier", type=int, default=256)
    p.add_argument("--qa-tolerance", type=float, default=0.05, help="allowed relative rise of Q&A CE")
    p.add_argument("--select", choices=["oncology_ce", "pubmed_ce", "cancer_vaccine_ce"], default="oncology_ce")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                   help="mixed precision (bf16 on TPU/A100/L4, fp16 + loss scaling on T4)")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--val-windows", type=int, default=256, help="held-out windows per PubMed tier")
    p.add_argument("--eval-seconds-estimate", type=float, default=60.0)
    p.add_argument("--skip-initial-eval", action="store_true")
    p.add_argument("--patience", type=int, default=0, help="evals without improvement; 0 = off")
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--measure-start", type=int, default=30)
    p.add_argument("--measure-steps", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--shuffle-buffer", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1234)
    return p


def main(argv=None):
    a = get_parser().parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.wrap_from:
        a.model_dir = str(build_wrapped_model(a))
    if a.device == "tpu":
        import torch_xla
        if hasattr(torch_xla, "launch"):
            torch_xla.launch(train, args=(a,))       # one process per chip
        else:
            import torch_xla.distributed.xla_multiprocessing as xmp
            xmp.spawn(train, args=(a,))
        return
    if "RANK" in os.environ or "LOCAL_RANK" in os.environ:   # already under torchrun
        train(0, a)
        return
    if a.device == "cuda":
        import torch
        n = a.num_devices or torch.cuda.device_count()
        if n < 1:
            raise SystemExit("no CUDA device visible")
    else:
        n = a.num_devices or 1
    if n == 1:
        train(0, a)
    else:
        import torch.multiprocessing as mp
        mp.spawn(_spawned, args=(a, n, _free_port()), nprocs=n, join=True)


if __name__ == "__main__":
    main()
