"""Download all MIRIAD-5.8M Parquet shards and full-fine-tune a native qa_tester MixtralLM.

Full parameter SFT, NOT LoRA/PEFT. Research use only. Does not claim clinical accuracy.
Run from any directory with --project pointing to Healthcare_MoE_QA_Tester.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

# Settings that may be changed on resume when the user explicitly allows it
# (--allow-resume-change). Everything else in the resume check stays locked.
CHANGEABLE_ON_RESUME = ("amp", "grad_accum", "lr", "batch_size")

EXPECTED_ROWS = 5_821_948
EXPECTED_SHARDS = 64
DATASET_REPO = "miriad/miriad-5.8M"
SYSTEM = "Provide accurate educational medical information, and acknowledge uncertainty."


def parquet_paths(data_dir: str | Path):
    files = sorted(Path(data_dir).glob("data/train-*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No MIRIAD Parquet files in {data_dir}/data/. Run the 'download' command first."
        )
    return files


def verify_dataset(data_dir, expected_rows=EXPECTED_ROWS, expected_shards=EXPECTED_SHARDS):
    import pyarrow.parquet as pq
    paths = parquet_paths(data_dir)
    total = 0
    for path in paths:
        pf = pq.ParquetFile(path)
        columns = set(pf.schema_arrow.names)
        required = {"question", "answer", "paper_id"}
        if not required.issubset(columns):
            raise RuntimeError(f"Bad MIRIAD schema in {path}: missing {sorted(required-columns)}")
        total += pf.metadata.num_rows
    report = {"repo": DATASET_REPO, "parquet_shards": len(paths), "rows": total,
              "compressed_bytes": sum(p.stat().st_size for p in paths),
              "verified_complete": len(paths) == expected_shards and total == expected_rows}
    print("[dataset] " + json.dumps(report), flush=True)
    if not report["verified_complete"]:
        raise RuntimeError(
            f"Incomplete/unexpected dataset: wanted {expected_shards} shards and {expected_rows:,} rows. "
            "Check download; do not call this a full-dataset training run."
        )
    return paths, report


def paper_is_validation(row: dict, seed: int, percent: float) -> bool:
    """Paper-level split prevents Q&A from the same paper entering train and validation."""
    paper = str(row.get("paper_id") or "").strip()
    # Fallback when paper_id missing; do not group all empty papers as one item.
    identity = paper if paper else str(row.get("qa_id") or row.get("question") or "")
    digest = hashlib.blake2b(f"{seed}:{identity}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64 < percent / 100.0


def tokenize_qa(tok, question, answer, seq_len):
    """Prompt/answer must exactly match native qa_tester inference/SFT formatting.

    All system+user+assistant-prefix tokens masked; only completion and EOS supervised.
    Long answers are truncated with EOS retained; metadata reports count.
    """
    import torch
    if not isinstance(question, str) or not question.strip():
        return None
    if not isinstance(answer, str) or not answer.strip():
        return None
    eos = tok.token_to_id("<eos>")
    if eos is None:
        raise ValueError("Checkpoint tokenizer has no <eos> token")
    bos = tok.token_to_id("<bos>")
    prompt = f"### System:\n{SYSTEM}\n\n### User:\n{question.strip()}\n\n### Assistant:\n"
    prompt_ids = ([bos] if bos is not None else []) + tok.encode(prompt).ids
    answer_ids = tok.encode(answer.strip()).ids
    # Preserve the whole prompt when it fits, otherwise reserve up to half the window.
    prompt_reservation = min(len(prompt_ids), max(4, seq_len // 2))
    max_answer_tokens = seq_len + 1 - prompt_reservation - 1  # leave space for EOS
    truncated = len(answer_ids) > max_answer_tokens
    answer_ids = answer_ids[:max_answer_tokens] + [eos]
    room_for_prompt = seq_len + 1 - len(answer_ids)
    prompt_ids = prompt_ids[-room_for_prompt:]
    ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    x = torch.tensor(ids[:-1], dtype=torch.long)
    y = torch.tensor(labels[1:], dtype=torch.long)
    assert 0 < x.numel() <= seq_len
    assert int((y != -100).sum()) == len(answer_ids)
    return x, y, truncated


def iter_parquet_rows(files, *, seed=42, shuffle_buffer=1024):
    """Stream the fixed validation sample using the existing sampling scheme."""
    from datasets import load_dataset
    ds = load_dataset("parquet", data_files={"train": [str(p) for p in files]},
                      split="train", streaming=True)
    ds = ds.select_columns(["qa_id", "paper_id", "question", "answer"])
    if shuffle_buffer > 1:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    yield from ds


def source_rows(files, start):
    """Yield stable source row IDs, seeking past completed Parquet row groups."""
    import pyarrow.parquet as pq

    offset = 0
    columns = ["qa_id", "paper_id", "question", "answer"]
    for path in files:
        with pq.ParquetFile(path) as shard:
            end = offset + shard.metadata.num_rows
            if end <= start:
                offset = end
                continue
            for group in range(shard.num_row_groups):
                end = offset + shard.metadata.row_group(group).num_rows
                if end <= start:
                    offset = end
                    continue
                for batch in shard.iter_batches(batch_size=1024, row_groups=[group], columns=columns):
                    for index, row in enumerate(batch.to_pylist(), start=offset):
                        if index >= start:
                            yield index, row
                    offset += batch.num_rows


class TrainingSampler:
    """Bounded shuffle with a checkpointable source cursor, buffer and RNG."""

    def __init__(self, files, seed, buffer_size, saved=None):
        self.files = files
        self.buffer_size = buffer_size
        self.rng = random.Random(seed)
        self.cursor = 0
        self.buffer = []
        if saved is not None:
            self.cursor = saved["cursor"]
            self.buffer = list(saved["buffer"])
            self.rng.setstate(saved["rng"])

    def state_dict(self):
        return {"cursor": self.cursor, "buffer": self.buffer, "rng": self.rng.getstate()}

    def __iter__(self):
        for item in source_rows(self.files, self.cursor):
            self.cursor = item[0] + 1
            if len(self.buffer) < self.buffer_size:
                self.buffer.append(item)
                continue
            index = self.rng.randrange(len(self.buffer))
            selected = self.buffer[index]
            self.buffer[index] = item
            yield selected
        while self.buffer:
            index = self.rng.randrange(len(self.buffer))
            self.buffer[index], self.buffer[-1] = self.buffer[-1], self.buffer[index]
            yield self.buffer.pop()


def dataset_signature(files):
    """Identify the ordered local shard snapshot used for source row IDs."""
    signature = []
    for path in files:
        stat = path.stat()
        signature.append((path.name, stat.st_size, stat.st_mtime_ns))
    return signature


def record_training_rows(bitmap, row_ids):
    """Set one bit per distinct source row that contributed to training."""
    added = 0
    for row_id in row_ids:
        index, bit = divmod(row_id, 8)
        mask = 1 << bit
        if not bitmap[index] & mask:
            bitmap[index] |= mask
            added += 1
    return added


def collect_validation(files, tok, seq_len, seed, val_pct, n, shuffle_buffer):
    """Fixed subset of paper-disjoint validation rows; kept small for CUDA evaluations."""
    examples = []
    for row in iter_parquet_rows(files, seed=seed+777777, shuffle_buffer=shuffle_buffer):
        if not paper_is_validation(row, seed, val_pct):
            continue
        try:
            z = tokenize_qa(tok, row.get("question"), row.get("answer"), seq_len)
        except Exception as exc:
            if "Unk token" in str(exc) and "not found in the vocabulary" in str(exc):
                continue
            raise
        if z is None:
            continue
        examples.append(z[:2])
        if len(examples) >= n:
            break
    if not examples:
        raise RuntimeError("No validation samples found. Check dataset fields/tokenizer/val-percent.")
    print(f"[validation] collected {len(examples)} held-out examples; no paper overlap by split rule")
    return examples


def mean_validation_ce(model, examples, device):
    import torch
    model.eval()
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for x, y in examples:
            x, y = x.unsqueeze(0).to(device), y.unsqueeze(0).to(device)
            output = model(x, labels=y)
            c = int((y != -100).sum().item())
            if not torch.isfinite(output["ce_loss"]).item():
                raise RuntimeError("Non-finite validation loss")
            loss_sum += float(output["ce_loss"]) * c
            n += c
    model.train()
    return loss_sum/n


def _fsync_path(path):
    """Force file contents to disk before it is renamed into place.

    Without this, Windows can persist the rename but not the data when the
    machine restarts, leaving a truncated optimizer.pt (seen at step 668,500).
    """
    with open(path, "rb+") as f:
        f.flush()
        os.fsync(f.fileno())


def _atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def pad_batch(samples):
    """Right-pad a list of (x, y) pairs. Padding labels are -100 (ignored).

    Causal attention means real tokens never attend to the right-side padding,
    so each example's logits are the same as when it is run on its own.
    """
    import torch
    longest = max(int(x.numel()) for x, _ in samples)
    xb = torch.zeros((len(samples), longest), dtype=torch.long)
    yb = torch.full((len(samples), longest), -100, dtype=torch.long)
    for i, (x, y) in enumerate(samples):
        xb[i, :x.numel()] = x
        yb[i, :y.numel()] = y
    return xb, yb


def save_model_only(model, tokenizer_src, config_src, folder):
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
    ptrs = [t.untyped_storage().data_ptr() for t in state.values()]
    if len(ptrs) != len(set(ptrs)):
        raise RuntimeError("Tied/shared tensors detected; cannot safely save via plain safetensors")
    tmp = folder / "model.safetensors.partial"
    save_file(state, str(tmp))
    _fsync_path(tmp)
    tmp.replace(folder / "model.safetensors")
    shutil.copyfile(tokenizer_src, folder / "tokenizer.json")
    shutil.copyfile(config_src, folder / "model_config.json")


def optimizer_on_cpu(optimizer):
    import torch
    # Make a fully independent copy. Mutating optimizer.state_dict() in place can
    # inadvertently move live optimizer state off GPU, breaking subsequent steps.
    def copy_cpu(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: copy_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [copy_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(copy_cpu(item) for item in value)
        return value
    return copy_cpu(optimizer.state_dict())


def save_checkpoint(model, optimizer, sources, output_root, state, *, best=False, keep_last=2, scaler=None,
                    sampler=None, training_rows=None, shards=None):
    import torch
    root = Path(output_root)
    folder = root / ("best" if best else f"step_{state['step']:09d}")
    save_model_only(model, sources[0], sources[1], folder)
    if not best:
        tmp = folder / "optimizer.pt.partial"
        with open(tmp, "wb") as f:
            torch.save({"optimizer": optimizer_on_cpu(optimizer),
                        "python_rng": random.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "data_progress": {"sampler": sampler.state_dict() if sampler is not None else None,
                                          "training_rows": bytes(training_rows),
                                          "shards": shards},
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                        "state": state, "grad_scaler": scaler.state_dict() if scaler is not None else None}, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(folder / "optimizer.pt")
    _atomic_write_text(folder / "trainer_state.json", json.dumps(state, indent=2))
    print(f"[saved] {folder}", flush=True)
    if not best:
        complete = sorted((p for p in root.glob("step_*")
                           if p.is_dir() and (p/"optimizer.pt").exists()), key=lambda p:p.name)
        for old in complete[:-keep_last]:
            shutil.rmtree(old)
    return folder


def train(args):
    import torch
    from pathlib import Path
    project = Path(args.project).expanduser().resolve()
    sys.path.insert(0, str(project))
    from qa_tester.engine import MedicalQAEngine, resolve_artifacts

    subset = Path(args.data_dir) / "subset_manifest.json"
    if subset.is_file():
        # Curated subset (e.g. build_cancer_vaccine_miriad.py): verify against its own manifest.
        manifest = json.loads(subset.read_text(encoding="utf-8"))
        print(f"[dataset] curated subset '{manifest.get('name')}' "
              f"({manifest['rows']:,} rows, {manifest['shards']} shards)", flush=True)
        files, report = verify_dataset(args.data_dir, expected_rows=manifest["rows"],
                                       expected_shards=manifest["shards"])
    else:
        files, report = verify_dataset(args.data_dir)
    checkpoint_dir = Path(args.model_dir).expanduser().resolve()
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Cannot find model directory: {checkpoint_dir}")
    out = Path(args.out).expanduser().resolve()
    if checkpoint_dir == out or checkpoint_dir in out.parents:
        raise ValueError("Output path cannot overwrite or reside inside original model directory")
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise RuntimeError(f"Output not empty: {out}. Specify --resume or a new output directory.")
    folder, cfg_src, tok_src, weights_src = resolve_artifacts(checkpoint_dir)
    engine = MedicalQAEngine.from_directory(checkpoint_dir, device=args.device)
    model, tok, device = engine.model, engine.tokenizer, engine.device
    if args.seq_len > engine.cfg.max_seq_len:
        raise ValueError("seq-len cannot exceed model configuration context")
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("Requested CUDA but model loaded on CPU")
    if args.amp and device.type != "cuda":
        raise RuntimeError("--amp requires CUDA")
    if args.amp and not hasattr(torch, 'amp'):
        raise RuntimeError("This PyTorch version does not provide torch.amp")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    for p in model.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scal = torch.amp.GradScaler("cuda", enabled=args.amp)
    # Resume from the original source model + saved optimizer and model weights.
    state = {"step":0,"epoch":0,"raw_seen_in_epoch":0,"train_examples_seen":0,
             "invalid_rows":0,"tokenizer_errors":0,"truncated_answers":0,
             "best_validation_ce":None,"seed":args.seed,"shuffle_buffer":args.shuffle_buffer,
             "val_percent":args.val_percent,"grad_accum":args.grad_accum,"seq_len":args.seq_len,
             "data_rows":report["rows"],"data_shards":report["parquet_shards"],
             "source_model":str(checkpoint_dir),"sft_method":"full-parameter","amp":args.amp,
             "lr":args.lr,"weight_decay":args.weight_decay,"warmup_steps":args.warmup_steps,
             "batch_size":args.batch_size}
    state["unique_train_examples_seen"] = 0
    training_rows = bytearray((report["rows"] + 7) // 8)
    shards = dataset_signature(files)
    sampler_state = None
    if args.resume:
        resume = Path(args.resume).expanduser().resolve()
        saved = torch.load(resume/"optimizer.pt", map_location="cpu", weights_only=True)
        progress = saved.get("data_progress")
        if progress is None:
            raise RuntimeError(
                "This checkpoint predates exact data resume. To start a new run from its weights, "
                "use it as --model-dir with a new --out and omit --resume."
            )
        if progress["shards"] != shards:
            raise RuntimeError("Cannot resume with changed MIRIAD Parquet shards")
        sampler_state = progress["sampler"]
        training_rows = bytearray(progress["training_rows"])
        old = dict(saved["state"])
        old.setdefault("batch_size", 1)  # checkpoints from before --batch-size existed
        allowed = set(args.allow_resume_change or [])
        changes = {}
        for field in ("seed","shuffle_buffer","val_percent","grad_accum","seq_len","data_rows","data_shards","source_model","amp","lr","weight_decay","warmup_steps","batch_size"):
            if old[field] != state[field]:
                if field not in allowed:
                    hint = (f" (allowed with --allow-resume-change {field})"
                            if field in CHANGEABLE_ON_RESUME else "")
                    raise RuntimeError(f"Cannot resume with changed {field}: {old[field]} != {state[field]}{hint}")
                changes[field] = [old[field], state[field]]
        # loading from the saved checkpoint uses the exact same native qa_tester engine.
        engine = MedicalQAEngine.from_directory(resume, device=args.device)
        model, device = engine.model, engine.device
        for p in model.parameters():p.requires_grad_(True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:  # the saved lr would otherwise survive a changed --lr
            group["lr"] = args.lr
        if args.amp:
            if saved.get("grad_scaler") is not None:
                scal.load_state_dict(saved["grad_scaler"])
            elif "amp" in changes:
                print("[resumed] AMP switched on: starting a fresh GradScaler", flush=True)
            else:
                raise RuntimeError("AMP checkpoint has no saved GradScaler state")
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda" and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        state = old
        if changes:
            for field, (before, after) in changes.items():
                state[field] = after
            state.setdefault("config_history", []).append({"at_step": state["step"], "changes": changes})
            print(f"[resumed] settings changed at step {state['step']}: {json.dumps(changes)}", flush=True)
        print(f"[resumed] step={state['step']} epoch={state['epoch']} "
              f"raw-in-epoch={state['raw_seen_in_epoch']} batch_size={state['batch_size']} "
              f"grad_accum={state['grad_accum']} examples/step={state['batch_size']*state['grad_accum']}")
    if args.max_steps and state["step"] >= args.max_steps:
        print(f"[already-complete] step={state['step']} has reached --max-steps={args.max_steps}")
        return
    valid = collect_validation(files, tok, args.seq_len, args.seed, args.val_percent,
                               args.eval_samples, args.shuffle_buffer)
    model.train()
    root = out
    root.mkdir(parents=True, exist_ok=True)
    sampler = None

    def save_progress():
        save_checkpoint(model, optimizer, (tok_src, cfg_src), root, state,
                        keep_last=args.keep_last, scaler=scal if args.amp else None,
                        sampler=sampler, training_rows=training_rows, shards=shards)

    def step_now(loss_sum, micro):
        if micro == 0:
            return
        if micro != args.grad_accum:
            scale = args.grad_accum / micro
            for p in model.parameters():
                if p.grad is not None:p.grad.mul_(scale)
        next_step = state["step"] + 1
        new_lr = args.lr * min(1.0, next_step / max(1, args.warmup_steps))
        for group in optimizer.param_groups:
            group["lr"] = new_lr
        if args.amp:
            scal.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if args.amp:
            scal.step(optimizer);scal.update()
        else:
            optimizer.step()
        if hasattr(model, "update_router_biases"):
            model.update_router_biases()  # MedSparse v2 aux-loss-free MoE balancing (no-op for v1)
        state["step"] += 1
        step = state["step"]
        if step == 1 or step % args.log_every == 0:
            print("[train] " + json.dumps({"step":step,"epoch":state["epoch"],
                "examples":state["train_examples_seen"],"raw_in_epoch":state["raw_seen_in_epoch"],
                "unique_examples":state["unique_train_examples_seen"],
                "last_train_ce":round(loss_sum/micro,6),"lr":new_lr,
                "truncated":state["truncated_answers"]}),flush=True)
        if step % args.eval_every == 0 or step == 1:
            val_loss = mean_validation_ce(model, valid, device)
            print(f"[validation] step={step} completion_ce={val_loss:.6f}",flush=True)
            if state["best_validation_ce"] is None or val_loss < state["best_validation_ce"]:
                state["best_validation_ce"] = val_loss
                save_checkpoint(model, optimizer, (tok_src,cfg_src), root, state,
                                best=True, keep_last=args.keep_last, scaler=scal if args.amp else None)
        if step % args.save_every == 0:
            save_progress()
        return

    for epoch in range(state["epoch"], args.epochs):
        state["epoch"] = epoch
        sampler = TrainingSampler(files, args.seed + epoch, args.shuffle_buffer, sampler_state)
        sampler_state = None
        print(f"[epoch] {epoch+1}/{args.epochs} starting after "
              f"{state['raw_seen_in_epoch']:,} emitted rows", flush=True)
        optimizer.zero_grad(set_to_none=True)
        micro, loss_sum = 0,0.0
        pending = []  # tokenized examples waiting to fill one micro-batch

        def run_microbatch(samples):
            """Forward/backward one micro-batch and record its source row IDs."""
            row_ids, samples = zip(*samples)
            nonlocal micro, loss_sum
            if len(samples) == 1:
                x, y = samples[0][0].unsqueeze(0), samples[0][1].unsqueeze(0)
            else:
                x, y = pad_batch(samples)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                output = model(x,labels=y)
                ce = output["ce_loss"]
                loss = output["loss"] / args.grad_accum
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss; stop and inspect optimizer/learning rate")
            if args.amp:
                scal.scale(loss).backward()
            else:
                loss.backward()
            state["train_examples_seen"] += len(samples)
            state["unique_train_examples_seen"] += record_training_rows(training_rows, row_ids)
            loss_sum += float(ce.detach())
            micro += 1

        def maybe_step(force=False):
            """Optimizer step after grad_accum micro-batches (or a final partial one)."""
            nonlocal micro, loss_sum
            if micro >= args.grad_accum or (force and micro):
                step_now(loss_sum,micro)
                optimizer.zero_grad(set_to_none=True)
                micro,loss_sum = 0,0.0
                return True
            return False

        for row_id, row in sampler:
            state["raw_seen_in_epoch"] += 1
            if paper_is_validation(row,args.seed,args.val_percent):
                continue
            try:
                example = tokenize_qa(tok,row.get("question"),row.get("answer"),args.seq_len)
            except Exception as ex:
                if "Unk token" in str(ex) and "not found in the vocabulary" in str(ex):
                    state["tokenizer_errors"] += 1
                    if state["tokenizer_errors"] <= 3:
                        print(f"[warning] Tokenizer missing <unk> for unseen characters; skipped row: {ex}")
                    continue
                raise
            if example is None:
                state["invalid_rows"] += 1
                continue
            x,y,truncated = example
            if truncated:state["truncated_answers"] += 1
            pending.append((row_id, (x, y)))
            if len(pending) < args.batch_size:
                continue
            # A checkpoint can only be written inside maybe_step(), right after this
            # micro-batch is trained, so raw_seen_in_epoch never counts untrained rows.
            run_microbatch(pending)
            pending = []
            if maybe_step():
                if args.max_steps and state["step"] >= args.max_steps:
                    save_progress()
                    print("[stopped] max_steps reached; resume with --resume <checkpoint> "
                          "--max-steps 0 to process the rest",flush=True)
                    return
        # Flush final partial micro-batch/step so no valid record is silently dropped.
        if pending:
            run_microbatch(pending)
            pending = []
        maybe_step(force=True)
        state["epoch"] = epoch+1
        state["raw_seen_in_epoch"] = 0
        sampler = None
        save_progress()
        print(f"[epoch-complete] {epoch+1} | training records consumed (cumulative): "
              f"{state['train_examples_seen']:,}",flush=True)
        if args.max_steps and state["step"] >= args.max_steps:
            break
    print(f"[complete] {args.epochs} epoch(s); full SFT train examples seen "
          f"{state['train_examples_seen']:,}; saved checkpoints in {root}")


def get_parser():
    p = argparse.ArgumentParser(description="Download all 5,821,948 MIRIAD Q&As and full-SFT native MoE")
    sub = p.add_subparsers(dest="command",required=True)
    d = sub.add_parser("download",help="Download all 64 Parquet shards (~7.58GB)")
    d.add_argument("--data-dir",required=True)
    v = sub.add_parser("verify",help="Verify 64 shards / 5,821,948 rows via Parquet metadata")
    v.add_argument("--data-dir",required=True)
    t = sub.add_parser("train",help="Full-parameter supervised fine-tuning; no LoRA")
    t.add_argument("--project",required=True)
    t.add_argument("--model-dir",required=True)
    t.add_argument("--data-dir",required=True)
    t.add_argument("--out",required=True)
    t.add_argument("--device",choices=["cuda","cpu","auto"],default="cuda")
    t.add_argument("--seq-len",type=int,default=192)
    t.add_argument("--grad-accum",type=int,default=4)
    t.add_argument("--epochs",type=int,default=1)
    t.add_argument("--max-steps",type=int,default=0,help="0=complete epoch; >0=smoke/pause at total step")
    t.add_argument("--lr",type=float,default=2e-5)
    t.add_argument("--weight-decay",type=float,default=0.01)
    t.add_argument("--grad-clip",type=float,default=1.0)
    t.add_argument("--warmup-steps",type=int,default=100)
    t.add_argument("--val-percent",type=float,default=2.0)
    t.add_argument("--eval-samples",type=int,default=64)
    t.add_argument("--eval-every",type=int,default=500)
    t.add_argument("--save-every",type=int,default=2000)
    t.add_argument("--log-every",type=int,default=100)
    t.add_argument("--keep-last",type=int,default=2)
    t.add_argument("--shuffle-buffer",type=int,default=1024)
    t.add_argument("--seed",type=int,default=42)
    t.add_argument("--amp",action="store_true",help="Experimental FP16 AMP (default FP32)")
    t.add_argument("--batch-size",type=int,default=1,
                   help="Examples per GPU forward pass (micro-batch). Examples per optimizer "
                        "step = batch-size x grad-accum. Default 1 = original behaviour")
    t.add_argument("--resume",help="Path to step_XXXXXXXXX directory with optimizer.pt")
    t.add_argument("--allow-resume-change",action="append",choices=CHANGEABLE_ON_RESUME,
                   help="Explicitly allow this setting to differ from the checkpoint on resume "
                        "(repeatable). The change is recorded in trainer_state.json config_history")
    return p


def main(argv=None):
    p = get_parser()
    a = p.parse_args(argv)
    if a.command == "download":
        from huggingface_hub import snapshot_download
        path=Path(a.data_dir).expanduser().resolve()
        path.mkdir(parents=True,exist_ok=True)
        print(f"[download] {DATASET_REPO} -> {path} (64 Parquet shards; ~7.58 GB compressed)")
        snapshot_download(repo_id=DATASET_REPO, repo_type="dataset", local_dir=str(path),
                          allow_patterns=["data/*.parquet","README.md"])
        verify_dataset(path)
        print("[download-complete] The entire source dataset is saved locally")
    elif a.command == "verify":
        verify_dataset(a.data_dir)
    else:
        if min(a.seq_len,a.grad_accum,a.epochs,a.eval_samples,a.eval_every,a.save_every,
               a.log_every,a.keep_last,a.shuffle_buffer,a.batch_size) <= 0 or a.max_steps < 0 or a.lr <= 0 or not (0 < a.val_percent < 50):
            p.error("Invalid positive training parameter, max-steps or val-percent")
        train(a)


if __name__ == "__main__":
    main()
