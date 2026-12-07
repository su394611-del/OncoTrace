"""Safe native checkpoint loading and autoregressive medical-Q&A generation."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import math
import time

import torch
from .config import ModelConfig
from .model import MixtralLM

DEFAULT_REPO = "sudhanshu42844/medsparse-healthcare-miriad-sft"
SYSTEM_PROMPT = "Provide accurate educational medical information, and acknowledge uncertainty."


class ModelSetupError(RuntimeError):
    """A missing, unsupported, or incompatible checkpoint/tokenizer/config."""


def resolve_artifacts(model_dir: str | Path):
    folder = Path(model_dir).expanduser().resolve()
    if not folder.is_dir():
        raise ModelSetupError(
            f"Model folder not found: {folder}\n"
            "Run python -m qa_tester download, then pass --model-dir with the downloaded folder.")
    config = next((folder / n for n in ("model_config.json", "config.json") if (folder / n).is_file()), None)
    tokenizer = folder / "tokenizer.json"
    checkpoints = [folder / n for n in ("model.pt", "model.safetensors", "pytorch_model.bin") if (folder / n).is_file()]
    # The original upload script uses model.pt; never silently pick unknown ckpts.
    if not config:
        raise ModelSetupError(f"Missing model_config.json in {folder}; custom architecture needs its exact config")
    if not tokenizer.is_file():
        raise ModelSetupError(f"Missing tokenizer.json in {folder}; cannot use an unrelated tokenizer")
    if not checkpoints:
        raise ModelSetupError(
            f"No supported checkpoint in {folder}. Expected model.pt or model.safetensors. "
            "An HF download of only the model card is insufficient.")
    return folder, config, tokenizer, checkpoints[0]


def check_tokenizer(path: Path, expected_vocab: int):
    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        raise ModelSetupError("tokenizers not installed. Run: python -m pip install -r requirements.txt") from e
    try:
        tok = Tokenizer.from_file(str(path))
    except Exception as exc:
        raise ModelSetupError(f"Cannot open tokenizer.json: {exc}") from exc
    size = tok.get_vocab_size()
    if size != expected_vocab:
        raise ModelSetupError(
            f"Vocab mismatch: tokenizer has {size} entries but model config expects {expected_vocab}. "
            "Use the tokenizer published with the checkpoint; do not resize the embedding table.")
    if tok.token_to_id("<eos>") is None:
        raise ModelSetupError("Tokenizer is missing required <eos> token")
    return tok


def read_weights(path: Path):
    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as e:
            raise ModelSetupError("Install safetensors: python -m pip install safetensors") from e
        data = load_file(str(path), device="cpu")
    else:
        try:
            # weights_only avoids executing serialized Python objects. mmap reduces copying.
            data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:
            data = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ModelSetupError(f"Unable to safely load native PyTorch checkpoint: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelSetupError("Expected a dictionary of PyTorch state tensors")
    for key in ("model", "model_state_dict", "state_dict"):
        if key in data and isinstance(data[key], dict):
            data = data[key]
            break
    if not data:
        raise ModelSetupError("The checkpoint does not contain model state tensors")
    if not all(isinstance(k, str) and torch.is_tensor(v) for k, v in data.items()):
        raise ModelSetupError("Checkpoint is not a plain model tensor state_dict")
    for prefix in ("module.", "_orig_mod."):
        if all(k.startswith(prefix) for k in data):
            data = {k[len(prefix):]: v for k, v in data.items()}
    return data


def choose_device(selection: str, param_bytes: int):
    if selection == "cpu":
        return torch.device("cpu")
    if selection == "cuda":
        if not torch.cuda.is_available():
            raise ModelSetupError("CUDA not available. Use --device cpu or install CUDA-enabled PyTorch")
        free, total = torch.cuda.mem_get_info()
        if param_bytes * 1.30 > free:
            raise ModelSetupError(
                f"CUDA memory may be insufficient (free={free/2**30:.2f} GiB, "
                f"float32 weights≈{param_bytes/2**30:.2f} GiB plus cache). "
                "Use --device cpu or a machine with sufficient GPU memory.")
        return torch.device("cuda")
    if selection != "auto":
        raise ModelSetupError("--device must be auto/cpu/cuda")
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if param_bytes * 1.30 <= free:
            return torch.device("cuda")
        print(f"[device] CUDA memory below conservative threshold; using CPU instead.", flush=True)
    return torch.device("cpu")


@dataclass
class GenerationResult:
    answer: str
    prompt_tokens: int
    output_tokens: int
    duration_seconds: float
    tokens_per_second: float
    stop_reason: str


class MedicalQAEngine:
    def __init__(self, model: MixtralLM, tokenizer: Any, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cfg = model.cfg

    @classmethod
    def from_directory(cls, model_dir: str | Path, device: str = "auto",
                       config_override=None):
        """Load model from directory.

        config_override: an optional ModelConfig with CLI-specified overrides
        (attention_mode, sliding_window, num_kv_heads). When given, it is used
        in place of the on-disk config — useful for running a global-attention
        checkpoint in sliding-window mode without editing the file.
        """
        folder, config_file, tokenizer_file, weight_file = resolve_artifacts(model_dir)
        if config_override is not None:
            cfg = config_override
            cfg.gradient_checkpointing = False
        else:
            cfg = ModelConfig.from_json(config_file)
            cfg.gradient_checkpointing = False  # Inference requires no activation checkpointing.
        tok = check_tokenizer(tokenizer_file, cfg.vocab_size)
        print(f"[checkpoint] {weight_file} (loading safely; may use substantial CPU memory)", flush=True)
        weights = read_weights(weight_file)
        # Exact key/shape validation: never proceed with random/unloaded weights.
        with torch.device("meta"):
            model = MixtralLM(cfg)
        try:
            model.load_state_dict(weights, strict=True, assign=True)
        except RuntimeError as exc:
            raise ModelSetupError(
                "Checkpoint does not match custom MixtralLM architecture/config. "
                f"Do not use standard AutoModel as a workaround. Details: {exc}") from exc
        if any(p.is_meta for p in model.parameters()):
            raise ModelSetupError("Some model tensors remained uninitialized; refusing inference")
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        target = choose_device(device, param_bytes)
        try:
            model = model.to(target).eval()
        except torch.cuda.OutOfMemoryError as exc:
            raise ModelSetupError("CUDA ran out of memory; rerun with --device cpu") from exc
        print(f"[ready] {model.count_parameters():,} parameters | device={target} | "
              f"config max_seq_len={cfg.max_seq_len} | weights={param_bytes/2**20:.1f} MiB", flush=True)
        return cls(model, tok, target)

    def build_prompt(self, question: str, system_prompt: str = SYSTEM_PROMPT) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")
        return f"### System:\n{system_prompt}\n\n### User:\n{question}\n\n### Assistant:\n"

    @torch.inference_mode()
    def answer(self, question: str, *, max_new_tokens: int = 96, temperature: float = 0.0,
               top_k: int = 40, top_p: float = 1.0, prefill_chunk: int = 128,
               system_prompt: str = SYSTEM_PROMPT):
        if max_new_tokens < 1 or prefill_chunk < 1:
            raise ValueError("max_new_tokens and prefill_chunk must be positive")
        if temperature < 0 or top_k < 0 or not (0 < top_p <= 1):
            raise ValueError("Use temperature >= 0, top_k >= 0 and 0 < top_p <= 1")
        prompt = self.build_prompt(question, system_prompt)
        tok = self.tokenizer
        try:
            ids = ([tok.token_to_id("<bos>")] if tok.token_to_id("<bos>") is not None else []) + tok.encode(prompt).ids
        except Exception as e:
            raise ModelSetupError(
                "Tokenizer could not encode this question; the original tokenizer may be missing a valid <unk> token. "
                f"Details: {e}") from e
        if not ids:
            raise ModelSetupError("Prompt encoded to zero tokens")
        if len(ids) + max_new_tokens > self.cfg.max_seq_len:
            raise ValueError(f"Prompt uses {len(ids)} tokens; {max_new_tokens} requested output tokens would "
                             f"exceed configured context {self.cfg.max_seq_len}. Shorten the question "
                             "or decrease --max-new-tokens (do not increase model config).")
        if max(ids) >= self.cfg.vocab_size or min(ids) < 0:
            raise ModelSetupError("Tokenizer produced out-of-range token ids")
        start = time.perf_counter()
        past, offset, last = None, 0, None
        for start_i in range(0, len(ids), prefill_chunk):
            piece = ids[start_i:start_i+prefill_chunk]
            last = self.model(torch.tensor([piece], dtype=torch.long, device=self.device),
                              offset=offset, past_key_values=past, use_cache=True)
            past = last["past_key_values"]
            offset += len(piece)
        gen_ids = []
        reason = "max_new_tokens"
        eos = tok.token_to_id("<eos>")
        for i in range(max_new_tokens):
            scores = last["logits"][0, -1, :].float()
            if temperature == 0:
                next_id = int(scores.argmax().item())
            else:
                scores = scores / temperature
                if top_k:
                    k = min(top_k, scores.numel())
                    cutoff = torch.topk(scores, k).values[-1]
                    scores = scores.masked_fill(scores < cutoff, -float("inf"))
                if top_p < 1:
                    sorted_scores, sorted_idx = torch.sort(scores, descending=True)
                    probs = torch.softmax(sorted_scores, dim=-1)
                    cumulative = probs.cumsum(-1)
                    remove = cumulative - probs > top_p
                    sorted_scores[remove] = -float("inf")
                    scores = torch.full_like(scores, -float("inf")).scatter(0, sorted_idx, sorted_scores)
                next_id = int(torch.multinomial(torch.softmax(scores, dim=-1), 1).item())
            if next_id == eos:
                reason = "eos"
                break
            gen_ids.append(next_id)
            if i+1 < max_new_tokens:
                last = self.model(torch.tensor([[next_id]], dtype=torch.long, device=self.device),
                                  offset=offset, past_key_values=past, use_cache=True)
                past = last["past_key_values"]
                offset += 1
        elapsed = time.perf_counter()-start
        text = tok.decode(gen_ids, skip_special_tokens=True).strip() if gen_ids else ""
        return GenerationResult(answer=text, prompt_tokens=len(ids), output_tokens=len(gen_ids),
                                duration_seconds=round(elapsed, 3),
                                tokens_per_second=round(len(gen_ids)/max(elapsed, 1e-9), 2),
                                stop_reason=reason)
