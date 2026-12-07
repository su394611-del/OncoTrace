"""Time-budgeted full-parameter SFT of wrapped MedSparse on the cancer-vaccine curriculum (TPU v5e-8 / v6e-8).

One TPU VM with 8 chips -> 8 data-parallel replicas (one process per chip). No LoRA.

* Sparse MoE everywhere (no dense expert evaluation). TPU: every batch is
  [per_chip_batch, seq_len] (right-padded, pad labels = -100) and the MoE runs with
  moe_dispatch="capacity": top-k tokens are routed into fixed-size per-expert buffers
  (GShard/Switch style), so only selected experts compute and shapes stay static (no
  per-step recompilation). GPU/CPU use sort-based "sparse" dispatch. Exported
  checkpoints are saved with "sparse".
* Curriculum order is kept: replica r takes global rows r, r+8, r+16, ... in file
  order, with a small local shuffle buffer. Held-out papers (paper-level split, seed
  42, 2%) are skipped, as in full_sft_miriad.py.
* Time budget: after warm-up the trainer measures step time on every chip, agrees on
  the slowest, and fixes the total step count so that training, evaluation and the
  final export fit into --max-hours. LR warm-up + cosine decay over that count.
* Every --eval-every steps: per-tier held-out CE (cancer_vaccine, cancer_immunology,
  replay = general medicine), all-reduced over chips. The best target CE is exported
  to <out>/best (loadable by qa_tester, cancer_vaccine_eval.py, full_sft_miriad.py).
  <out>/last holds model + optimizer for --resume (e.g. after preemption).

TPU VM:   PJRT_DEVICE=TPU python MIRIAD_5_8M_Full_Parameter_SFT/tpu_train_cancer_vaccine.py \
              --project . --model-dir models/medsparse_miriad_gqa_swa_moe \
              --data-dir datasets/miriad-cancer-vaccine --out models/cv_tpu_run1 --max-hours 2.5
CPU test: python ... --device cpu --per-chip-batch 2 --seq-len 192 --max-steps 20
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_cancer_vaccine_miriad import classify  # noqa: E402
from full_sft_miriad import paper_is_validation, tokenize_qa  # noqa: E402
import router_training as rtrain  # noqa: E402

EVAL_TIERS = ("cancer_vaccine", "cancer_immunology", "replay")
TARGET_TIERS = ("cancer_vaccine", "cancer_immunology")
VAL_SEED, VAL_PCT = 42, 2.0


# ----------------------------------------------------------------------------- data
def shard_files(data_dir: Path):
    files = sorted((data_dir / "data").glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet shards in {data_dir / 'data'}")
    return files


def _encode(tok, row, seq_len, pad_id):
    import torch
    try:
        z = tokenize_qa(tok, row.get("question"), row.get("answer"), seq_len)
    except Exception as exc:                        # same tolerance as full_sft_miriad.py
        if "Unk token" in str(exc):
            return None
        raise
    if z is None:
        return None
    x, y = z[0], z[1]
    n = x.numel()
    xp = torch.full((seq_len,), pad_id, dtype=torch.long)
    yp = torch.full((seq_len,), -100, dtype=torch.long)
    xp[:n], yp[:n] = x, y
    return xp, yp


class CurriculumShard(IterableDataset):
    """Training rows for one replica, in curriculum order with a local shuffle buffer."""

    def __init__(self, files, tokenizer_path, seq_len, rank, world, seed, epoch, shuffle_buffer):
        self.files, self.tok_path, self.seq_len = [str(f) for f in files], str(tokenizer_path), seq_len
        self.rank, self.world, self.seed, self.epoch = rank, world, seed, epoch
        self.shuffle_buffer = shuffle_buffer

    def __iter__(self):
        import pyarrow.parquet as pq
        from tokenizers import Tokenizer
        info = get_worker_info()
        nw, wid = (info.num_workers, info.id) if info else (1, 0)
        tok = Tokenizer.from_file(self.tok_path)
        pad_id = tok.token_to_id("<pad>") or 0
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 7919 + self.rank * 31 + wid)
        buf, i = [], -1
        for f in self.files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(columns=["qa_id", "paper_id", "question", "answer"],
                                         batch_size=4096):
                for row in batch.to_pylist():
                    i += 1
                    if i % self.world != self.rank or (i // self.world) % nw != wid:
                        continue
                    if paper_is_validation(row, VAL_SEED, VAL_PCT):
                        continue
                    ex = _encode(tok, row, self.seq_len, pad_id)
                    if ex is None:
                        continue
                    buf.append(ex)
                    if len(buf) >= self.shuffle_buffer:
                        yield buf.pop(rng.randrange(len(buf)))
        rng.shuffle(buf)
        yield from buf


class FixedBatches:
    """Exactly `n` batches per epoch on every replica (XLA collectives need equal step counts);
    cycles the underlying loader if it runs short."""

    def __init__(self, make_loader, n, skip=0):
        self.make_loader, self.n, self.skip = make_loader, n, skip

    def __len__(self):
        return self.n - self.skip

    def __iter__(self):
        it, produced = iter(self.make_loader()), 0
        while produced < self.n:
            try:
                b = next(it)
            except StopIteration:
                it = iter(self.make_loader())
                continue
            produced += 1
            if produced > self.skip:
                yield b


def collect_validation(files, tokenizer_path, seq_len, per_tier):
    import torch
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    pad_id = tok.token_to_id("<pad>") or 0
    out, seen = {t: [] for t in EVAL_TIERS}, set()
    for f in files:
        pf = pq.ParquetFile(f)
        cols = [c for c in ("qa_id", "paper_id", "question", "answer", "paper_title", "specialty", "tier")
                if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(columns=cols, batch_size=8192):
            for r in batch.to_pylist():
                key = r.get("qa_id") or r.get("question")
                if key in seen or not paper_is_validation(r, VAL_SEED, VAL_PCT):
                    continue
                seen.add(key)
                tier = r.get("tier") or classify(r)
                if tier in out and len(out[tier]) < per_tier:
                    ex = _encode(tok, r, seq_len, pad_id)
                    if ex is not None:
                        out[tier].append(ex)
        if all(len(v) >= per_tier for v in out.values()):
            break
    return {t: (torch.stack([e[0] for e in v]), torch.stack([e[1] for e in v])) for t, v in out.items() if v}


# ----------------------------------------------------------------------------- model io
def load_model(project: Path, model_dir: Path, dispatch: str, capacity_factor: float = 1.5):
    sys.path.insert(0, str(project))
    from qa_tester.config import ModelConfig
    from qa_tester.model import MixtralLM
    from safetensors.torch import load_file
    cfg_file = next(model_dir / n for n in ("config.json", "model_config.json") if (model_dir / n).is_file())
    cfg = ModelConfig.from_json(cfg_file)
    cfg.gradient_checkpointing = False
    cfg.moe_dispatch = dispatch
    cfg.moe_capacity_factor = capacity_factor
    model = MixtralLM(cfg)
    state = {k.removeprefix("_orig_mod.").removeprefix("module."): v
             for k, v in load_file(str(model_dir / "model.safetensors"), device="cpu").items()}
    model.load_state_dict(state, strict=True)
    return model


def export(model, folder: Path, tokenizer_src: Path, extra: dict):
    """Write an inference/SFT-ready folder (sparse dispatch, safetensors). Caller: master only."""
    from safetensors.torch import save_file
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    tmp = folder / "model.safetensors.partial"
    save_file(state, str(tmp))
    tmp.replace(folder / "model.safetensors")
    cfg = model.cfg.to_dict()
    cfg.update(moe_dispatch="sparse", gradient_checkpointing=False)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    shutil.copy2(tokenizer_src, folder / "tokenizer.json")
    (folder / "trainer_state.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------- runtime
class Runtime:
    """One training loop for TPU (torch_xla, one process per chip), CUDA (1 GPU, or N GPUs
    via torchrun + DDP) and CPU. CUDA uses bf16 autocast where supported (A100/L4/H100) and
    fp16 + loss scaling where not (T4)."""

    def __init__(self, kind: str):
        import os
        import torch
        self.kind = kind
        self.scaler = None
        self.amp_dtype = None
        if kind == "tpu":
            import torch_xla
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.parallel_loader as pl
            import torch_xla.runtime as xr
            self.xm, self.pl = xm, pl
            self.device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
            self.world, self.rank = xr.world_size(), xr.global_ordinal()
        elif kind == "cuda":
            import torch.distributed as dist
            self.dist = dist
            self.world = int(os.environ.get("WORLD_SIZE", "1"))
            self.rank = int(os.environ.get("RANK", "0"))
            local = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local)
            self.device = torch.device("cuda", local)
            if self.world > 1 and not dist.is_initialized():
                dist.init_process_group("nccl" if dist.is_nccl_available() else "gloo")   # gloo: Windows
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            if self.amp_dtype == torch.float16:
                self.scaler = torch.amp.GradScaler("cuda")
        else:
            # CPU: single process, or N processes over gloo (used to test the multi-replica path)
            import torch.distributed as dist
            self.dist = dist
            self.device = torch.device("cpu")
            self.world = int(os.environ.get("WORLD_SIZE", "1"))
            self.rank = int(os.environ.get("RANK", "0"))
            if self.world > 1 and not dist.is_initialized():
                dist.init_process_group("gloo")

    @property
    def master(self):
        return self.rank == 0

    @property
    def distributed_cuda(self):
        """True for torch.distributed replicas (CUDA DDP, or CPU/gloo); TPU uses torch_xla."""
        return self.kind in ("cuda", "cpu") and self.world > 1

    def all_sum(self, t):
        if self.kind == "tpu":
            return self.xm.all_reduce(self.xm.REDUCE_SUM, t)
        if self.distributed_cuda:
            t = t.clone()
            self.dist.all_reduce(t)
        return t

    def agree_max(self, tag: str, value: float) -> float:
        if self.kind == "tpu":
            return float(self.xm.mesh_reduce(tag, value, max))
        if self.distributed_cuda:
            import torch
            t = torch.tensor([float(value)], device=self.device)
            self.dist.all_reduce(t, op=self.dist.ReduceOp.MAX)
            return float(t.item())
        return float(value)

    def sync(self):
        if self.kind == "tpu":
            self.xm.mark_step()
            self.xm.wait_device_ops()
        elif self.kind == "cuda":
            import torch
            torch.cuda.synchronize(self.device)

    def barrier(self, tag):
        if self.kind == "tpu":
            self.xm.rendezvous(tag)
        elif self.distributed_cuda:
            self.dist.barrier()

    def wrap_loader(self, loader):
        return self.pl.MpDeviceLoader(loader, self.device) if self.kind == "tpu" else loader

    def wrap_model(self, model):
        """DDP for multi-GPU CUDA; the bare model everywhere else."""
        if self.distributed_cuda:
            from torch.nn.parallel import DistributedDataParallel
            # sparse MoE: an expert can receive no tokens on a step -> unused parameters
            ids = [self.device.index] if self.kind == "cuda" else None
            return DistributedDataParallel(model, device_ids=ids, find_unused_parameters=True)
        return model

    def backward(self, loss):
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def reduce_and_step(self, optimizer, params, clip):
        import torch
        if self.kind == "tpu":
            self.xm.reduce_gradients(optimizer)
        if self.scaler is not None:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, clip)
            self.scaler.step(optimizer)
            self.scaler.update()
            return
        torch.nn.utils.clip_grad_norm_(params, clip)
        optimizer.step()

    def autocast(self, enabled):
        import contextlib
        import torch
        if enabled and self.kind == "tpu":
            return torch.autocast("xla", dtype=torch.bfloat16)
        if enabled and self.kind == "cuda":
            return torch.autocast("cuda", dtype=self.amp_dtype)
        return contextlib.nullcontext()

    def save_optimizer(self, opt, path):
        import torch
        if self.kind == "tpu":
            self.xm.save(opt.state_dict(), str(path), master_only=True, global_master=True)
        elif self.master:
            torch.save(opt.state_dict(), path)

    def close(self):
        if self.distributed_cuda and self.dist.is_initialized():
            self.dist.destroy_process_group()

    def print(self, *args):
        if self.master:
            print(*args, flush=True)


def unwrap(model):
    return getattr(model, "module", model)


def evaluate(model, rt, val, eval_batch, bf16):
    """Per-tier held-out completion CE, summed across replicas."""
    import torch
    import torch.nn.functional as F
    model.eval()
    sums = {}
    with torch.no_grad():
        for tier, (X, Y) in val.items():
            n = (X.shape[0] // (rt.world * eval_batch)) * rt.world * eval_batch
            if n == 0:
                continue
            Xr, Yr = X[:n][rt.rank::rt.world], Y[:n][rt.rank::rt.world]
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
    res = {t: round(float(a.cpu()) / max(1.0, float(b.cpu())), 5) for t, (a, b) in sums.items()}
    tgt = [sums[t] for t in TARGET_TIERS if t in sums]
    res["target_ce"] = round(sum(float(a.cpu()) for a, _ in tgt) / max(1.0, sum(float(b.cpu()) for _, b in tgt)), 5) \
        if tgt else float("nan")
    return res


def lr_at(step, total, warmup, peak, min_ratio):
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


# ----------------------------------------------------------------------------- training
def train(index, a):
    import torch
    from torch.utils.data import DataLoader

    rt = Runtime(a.device)
    t_start = time.time()
    budget = a.max_hours * 3600 - a.reserve_minutes * 60
    data_dir, out = Path(a.data_dir), Path(a.out)
    files = shard_files(data_dir)
    manifest = json.loads((data_dir / "subset_manifest.json").read_text(encoding="utf-8")) \
        if (data_dir / "subset_manifest.json").is_file() else {"rows": None}
    tok_path = Path(a.model_dir) / "tokenizer.json"
    resume = Path(a.resume) if a.resume else None
    src = resume if resume else Path(a.model_dir)
    dispatch = "capacity" if a.device == "tpu" else "sparse"
    core = load_model(Path(a.project), src, dispatch, a.capacity_factor).to(rt.device).train()
    model = rt.wrap_model(core)
    opt = rtrain.build_optimizer(core, a.lr, a.weight_decay)     # router / decay / no-decay groups
    state = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best_target_ce": None, "total_steps": None,
             "evals": []}
    if resume:
        opt.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu", weights_only=True))
        state.update(json.loads((resume / "trainer_state.json").read_text(encoding="utf-8")))
        rt.print(f"[resume] step {state['step']} epoch {state['epoch']} batch {state['batch_in_epoch']}")

    rows = manifest.get("rows")
    if rows is None:
        import pyarrow.parquet as pq
        rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    gbatch = a.per_chip_batch * rt.world
    steps_per_epoch = max(1, int(rows * 0.97) // gbatch)          # ~2% held out + tokenizer skips
    planned = a.max_steps or steps_per_epoch * a.epochs
    # Resume keeps the saved plan (so the LR schedule continues) unless --max-steps overrides it;
    # the speed measurement below can still shrink it to fit the remaining time budget.
    total = a.max_steps or state["total_steps"] or planned
    first_step = state["step"]
    rt.print(json.dumps({"stage": "tpu-cancer-vaccine-sft", "device": a.device, "replicas": rt.world,
                         "per_chip_batch": a.per_chip_batch, "global_batch": gbatch, "seq_len": a.seq_len,
                         "rows": rows, "steps_per_epoch": steps_per_epoch, "planned_steps": planned,
                         "parameters": core.count_parameters(), "moe_dispatch": dispatch,
                         "lora": False, "max_hours": a.max_hours}))

    val = collect_validation(files, tok_path, a.seq_len, a.val_per_tier)
    rt.print("[validation] " + json.dumps({t: int(v[0].shape[0]) for t, v in val.items()}))
    reduce_fn = rt.all_sum if a.device == "tpu" else None   # CUDA DDP: torch.distributed default

    def checkpoint(kind, metrics=None):
        rt.sync()
        folder = out / kind
        if rt.master:
            extra = dict(state, saved_at_step=state["step"], metrics=metrics or {},
                         elapsed_min=round((time.time() - t_start) / 60, 1))
            export(core, folder, tok_path, extra)
        rt.barrier(f"exported-{kind}-{state['step']}")
        if kind == "last":
            rt.save_optimizer(opt, folder / "optimizer.pt")
        rt.print(f"[saved] {folder} (step {state['step']})")
        rt.barrier(f"ckpt-{kind}-{state['step']}")

    def run_eval():
        res = evaluate(model, rt, val, a.eval_batch, a.bf16)
        res["step"] = state["step"]
        state["evals"].append(res)
        best = state["best_target_ce"]
        improved = best is None or res["target_ce"] < best - 1e-4
        rt.print("[validation] " + json.dumps(res) + ("  *best*" if improved else ""))
        if improved:
            state["best_target_ce"] = res["target_ce"]
            checkpoint("best", res)
        return improved

    if state["step"] == 0 and not a.skip_initial_eval:
        run_eval()                                   # baseline = wrapped MIRIAD model

    measured, bad_evals, stop = False, 0, False
    t_measure = None
    while state["step"] < total and not stop:
        epoch = state["epoch"]

        def make_loader(epoch=epoch):
            ds = CurriculumShard(files, tok_path, a.seq_len, rt.rank, rt.world, a.seed, epoch, a.shuffle_buffer)
            return DataLoader(ds, batch_size=a.per_chip_batch, num_workers=a.num_workers, drop_last=True,
                              persistent_workers=False, prefetch_factor=4 if a.num_workers else None)

        batches = FixedBatches(make_loader, steps_per_epoch, skip=state["batch_in_epoch"])
        for x, y in rt.wrap_loader(batches):
            if a.device != "tpu":
                x, y = x.to(rt.device, non_blocking=True), y.to(rt.device, non_blocking=True)
            stage, lr = rtrain.set_learning_rates(
                opt, state["step"], total, peak=a.lr, warmup=a.warmup_steps, min_ratio=a.min_lr_ratio,
                router_only_steps=a.router_only_steps, router_lr_mult=a.router_lr_mult,
                router_lr_mult_after=a.router_lr_mult_after)
            opt.zero_grad(set_to_none=True)
            with rt.autocast(a.bf16):
                outp = model(x, labels=y)
            rt.backward(outp["loss"])
            rt.reduce_and_step(opt, model.parameters(), a.grad_clip)
            log_now = (state["step"] + 1) % a.log_every == 0 or state["step"] == 0
            rstats = rtrain.router_stats(core) if log_now else None
            core.update_router_biases(reduce_fn=reduce_fn)
            state["step"] += 1
            state["batch_in_epoch"] += 1
            step = state["step"]

            if step % a.log_every == 0 or step == 1:
                ce, aux = outp["ce_loss"].detach(), outp["aux_loss"].detach()

                def _log(ce=ce, aux=aux, step=step, lr=lr, stage=stage, rstats=rstats):
                    el = time.time() - t_start
                    rt.print(json.dumps({"step": step, "total": total, "epoch": epoch, "stage": stage,
                                         "train_ce": round(float(ce), 4), "aux": round(float(aux), 4),
                                         "lr": round(lr, 8), "router": rtrain.stats_to_json(rstats or {}),
                                         "elapsed_min": round(el / 60, 1)}))
                if a.device == "tpu":
                    rt.xm.add_step_closure(_log)
                elif rt.master:
                    _log()

            # Fix the total step count from measured speed (all replicas agree on the slowest).
            # Counted from this launch, so a resumed run re-measures against its remaining budget.
            ran = step - first_step
            if not measured and ran == a.measure_start:
                rt.sync()
                t_measure = time.time()
            if not measured and t_measure is not None and ran == a.measure_start + a.measure_steps:
                rt.sync()
                sec = rt.agree_max("sec_per_step", (time.time() - t_measure) / a.measure_steps)
                elapsed = rt.agree_max("elapsed", time.time() - t_start)
                n_evals = max(1, (total - step) // max(1, a.eval_every))
                eval_cost = rt.agree_max("eval_cost", a.eval_seconds_estimate)
                fit = step + int(max(0.0, budget - elapsed - n_evals * eval_cost) / max(sec, 1e-6))
                total = max(step + 1, min(total, fit))
                state["total_steps"] = total
                measured = True
                rt.print(json.dumps({"measured_sec_per_step": round(sec, 4), "tokens_per_sec":
                                     int(gbatch * a.seq_len / max(sec, 1e-6)), "planned_steps": planned,
                                     "resumed_from_step": first_step,
                                     "steps_fitting_budget": fit, "total_steps": total,
                                     "epochs_covered": round(total / steps_per_epoch, 2)}))

            if step % a.eval_every == 0 or step >= total:
                bad_evals = 0 if run_eval() else bad_evals + 1
                if a.patience and bad_evals >= a.patience:
                    rt.print(f"[early-stop] no target improvement for {bad_evals} evaluations")
                    stop = True
            if a.save_every and step % a.save_every == 0:
                checkpoint("last")
            hard = rt.agree_max("hard_deadline", float(time.time() - t_start > a.max_hours * 3600 - 300)) \
                if step % a.log_every == 0 else 0.0
            if stop or step >= total or hard:
                if hard:
                    rt.print("[deadline] stopping 5 minutes before --max-hours")
                    stop = True
                break
        else:
            state["epoch"] += 1
            state["batch_in_epoch"] = 0
            continue
        break

    if state["evals"] and state["evals"][-1]["step"] != state["step"]:
        run_eval()
    if not (a.save_every and state["step"] % a.save_every == 0):
        checkpoint("last")
    if a.device == "tpu" and a.xla_metrics and rt.master:
        import torch_xla.debug.metrics as met
        compiles = met.metric_data("CompileTime")
        print(json.dumps({"xla_compilations": compiles[0] if compiles else 0,
                          "xla_executions": (met.metric_data("ExecuteTime") or [0])[0]}), flush=True)
    if rt.master:
        summary = {"steps": state["step"], "best_target_ce": state["best_target_ce"],
                   "baseline": state["evals"][0] if state["evals"] else None,
                   "final": state["evals"][-1] if state["evals"] else None,
                   "elapsed_min": round((time.time() - t_start) / 60, 1),
                   "replicas": rt.world, "global_batch": gbatch, "lora": False}
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[done] " + json.dumps(summary), flush=True)
    rt.close()


def get_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--project", required=True, help="Healthcare_MoE_QA_Tester folder (contains qa_tester/)")
    p.add_argument("--model-dir", required=True, help="wrapped model (medsparse_wrapper build output)")
    p.add_argument("--data-dir", required=True, help="build_cancer_vaccine_miriad.py output")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", default="", help="<out>/last to continue after preemption")
    p.add_argument("--device", choices=["tpu", "cuda", "cpu"], default="tpu",
                   help="cuda: 1 GPU, or N GPUs with: torchrun --nproc_per_node=N <script> --device cuda ...")
    p.add_argument("--capacity-factor", type=float, default=1.5,
                   help="TPU sparse MoE: expert buffer slots = factor * tokens * top_k / experts")
    p.add_argument("--max-hours", type=float, default=2.5)
    p.add_argument("--reserve-minutes", type=float, default=10, help="kept free for final eval + export")
    p.add_argument("--epochs", type=int, default=3, help="upper bound; the time budget usually decides")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=256,
                   help="curriculum examples average 138 tokens (p95 195); 256 covers ~all with little padding")
    p.add_argument("--per-chip-batch", type=int, default=32, help="x 8 chips = 256 sequences/step")
    p.add_argument("--lr", type=float, default=6e-5,
                   help="peak LR; MIRIAD SFT used 2e-5 at 4 sequences/step, scaled up for 256")
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--router-only-steps", type=int, default=500,
                   help="router warm-up stage (only MoE gates learn); capped at 1/4 of the run; 0 = off")
    p.add_argument("--router-lr-mult", type=float, default=5.0, help="router LR multiplier in the router stage")
    p.add_argument("--router-lr-mult-after", type=float, default=1.0, help="router LR multiplier afterwards")
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--val-per-tier", type=int, default=512)
    p.add_argument("--eval-seconds-estimate", type=float, default=60.0)
    p.add_argument("--patience", type=int, default=4, help="evals without target improvement; 0 = off")
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--measure-start", type=int, default=30, help="steps excluded from timing (XLA compile)")
    p.add_argument("--measure-steps", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--shuffle-buffer", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-initial-eval", action="store_true")
    p.add_argument("--xla-metrics", action="store_true", help="print XLA compile/execute counts at the end")
    return p


def main(argv=None):
    a = get_parser().parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.device == "tpu":
        import torch_xla
        if hasattr(torch_xla, "launch"):
            torch_xla.launch(train, args=(a,))
        else:
            import torch_xla.distributed.xla_multiprocessing as xmp
            xmp.spawn(train, args=(a,))
    else:
        train(0, a)


if __name__ == "__main__":
    main()
