"""Tokenise the MedRAG/PubMed corpus (23.9M abstracts, 70 GB JSONL) for continued pre-training.

Each abstract becomes   title + "\n" + content + <eos>   with the MIRIAD model's own
tokenizer (byte-level BPE, 30,001 tokens -> fits uint16). Documents are routed to an
oncology tier with the same regexes as the MIRIAD cancer-vaccine curriculum, and 0.5% of
PMIDs (hash split) are held out for validation:

  <out>/train/<tier>/<file>.bin     uint16 token streams (documents packed, <eos>-separated)
  <out>/val/<tier>/<file>.bin
  <out>/done/<file>.json            per-file counts (resume marker)
  <out>/manifest.json               totals per split and tier (rewritten after every file)

Tiers: cancer_vaccine, cancer_immunology, oncology, vaccinology, general.

Sources
  --src E:\\PUbMed\\medrag-pubmed\\chunk          offline copy (laptop/desktop)
  --hf-repo MedRAG/pubmed                        download each chunk file, tokenise, delete
                                                 (cloud VMs; keeps local disk use small)

  python pubmed/prepare_pubmed.py --src E:\\PUbMed\\medrag-pubmed\\chunk ^
         --tokenizer hf_release\\medsparse-healthcare-miriad-sft\\tokenizer.json ^
         --out E:\\PUbMed\\tokens --workers 6

Resumable: rerun the same command and finished files are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

TIERS = ("cancer_vaccine", "cancer_immunology", "oncology", "vaccinology", "general")
SPLITS = ("train", "val")
EOS_TOKEN = "<eos>"
HERE = Path(__file__).resolve().parent


def _load_regexes():
    sys.path.insert(0, str(HERE.parent / "MIRIAD_5_8M_Full_Parameter_SFT"))
    try:
        from build_cancer_vaccine_miriad import CANCER, IMMUNO, VACCINE, VACCINOLOGY
        return CANCER, VACCINE, IMMUNO, VACCINOLOGY
    except ImportError:                      # standalone copy: same patterns, abridged
        cancer = re.compile(r"\b(cancers?|tumou?rs?|carcinoma\w*|lymphoma\w*|leuka?emi\w*|melanoma\w*|"
                            r"sarcoma\w*|metasta\w*|oncolog\w*|neoplas\w*|glioma\w*|myeloma\w*|malignan\w*)\b", re.I)
        vaccine = re.compile(r"\b(vaccin\w*|neoantigen\w*|tumou?r antigen\w*|dendritic[- ]cell\w*|oncolytic\w*)\b", re.I)
        immuno = re.compile(r"\b(immunotherap\w*|checkpoint inhibit\w*|pd-1|pd-l1|ctla-4|car[- ]?t|"
                            r"tumou?r microenvironment|cd8\+?)\b", re.I)
        vaccinology = re.compile(r"\b(vaccin\w*|immuni[sz]ation\w*|immunogenicity|seroconversion)\b", re.I)
        return cancer, vaccine, immuno, vaccinology


CANCER, VACCINE, IMMUNO, VACCINOLOGY = _load_regexes()


def classify_abstract(title: str, content: str) -> str:
    """Tier of one abstract. Cancer must be in the title or the first 1,500 characters, so that
    a passing mention deep in an unrelated abstract does not count as oncology."""
    head = f"{title} {content[:1500]}"
    if CANCER.search(head):
        if VACCINE.search(head):
            return "cancer_vaccine"
        if IMMUNO.search(head):
            return "cancer_immunology"
        return "oncology"
    if VACCINOLOGY.search(head):
        return "vaccinology"
    return "general"


def is_validation(pmid, percent: float, seed: int = 42) -> bool:
    d = hashlib.blake2b(f"{seed}:{pmid}".encode(), digest_size=8).digest()
    return int.from_bytes(d, "big") / 2**64 < percent / 100.0


class SafeEncoder:
    """Batch encoder that survives the rare character the byte-level vocabulary lacks
    (e.g. private-use U+E001, ~1 in 20,000 abstracts): such characters are dropped."""

    def __init__(self, tokenizer_path: str):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.eos = self.tok.token_to_id(EOS_TOKEN)
        if self.eos is None:
            raise ValueError("tokenizer has no <eos>")
        if self.tok.get_vocab_size() > 65535:
            raise ValueError("vocabulary does not fit uint16")
        self.bad_chars: set[str] = set()
        self.repaired = 0

    def _clean(self, text: str) -> str:
        if self.bad_chars:
            text = "".join(c for c in text if c not in self.bad_chars)
        try:
            self.tok.encode(text)
            return text
        except Exception:
            pass
        for c in set(text):
            try:
                self.tok.encode(c)
            except Exception:
                self.bad_chars.add(c)
        self.repaired += 1
        return "".join(c for c in text if c not in self.bad_chars)

    def encode(self, texts: list[str]) -> list[list[int]]:
        try:
            return [e.ids for e in self.tok.encode_batch(texts)]
        except Exception:
            return [self.tok.encode(self._clean(t)).ids for t in texts]


def process_file(path: str, out: str, tokenizer_path: str, val_percent: float, batch_docs: int = 2048) -> dict:
    import numpy as np
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    enc = SafeEncoder(tokenizer_path)
    out_p, stem = Path(out), Path(path).stem
    handles, counts = {}, {s: {t: {"docs": 0, "tokens": 0} for t in TIERS} for s in SPLITS}

    def handle(split, tier):
        key = (split, tier)
        if key not in handles:
            d = out_p / split / tier
            d.mkdir(parents=True, exist_ok=True)
            handles[key] = open(d / f"{stem}.bin.partial", "wb")
        return handles[key]

    def flush(batch):
        ids = enc.encode([t for _, _, t in batch])
        for (split, tier, _), toks in zip(batch, ids):
            arr = np.asarray(toks + [enc.eos], dtype=np.uint16)
            handle(split, tier).write(arr.tobytes())
            counts[split][tier]["docs"] += 1
            counts[split][tier]["tokens"] += int(arr.size)

    t0, batch, skipped = time.time(), [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            title, content = (row.get("title") or "").strip(), (row.get("content") or "").strip()
            if not content:
                skipped += 1
                continue
            pmid = row.get("PMID") or row.get("id")
            split = "val" if is_validation(pmid, val_percent) else "train"
            batch.append((split, classify_abstract(title, content), f"{title}\n{content}" if title else content))
            if len(batch) >= batch_docs:
                flush(batch)
                batch = []
    if batch:
        flush(batch)
    for (split, tier), h in handles.items():
        h.close()
        part = out_p / split / tier / f"{stem}.bin.partial"
        part.replace(part.with_suffix(""))            # atomic: only complete files count
    result = {"file": Path(path).name, "counts": counts, "skipped_empty": skipped,
              "repaired_docs": enc.repaired, "dropped_chars": sorted(hex(ord(c)) for c in enc.bad_chars),
              "seconds": round(time.time() - t0, 1)}
    done = out_p / "done"
    done.mkdir(parents=True, exist_ok=True)
    (done / f"{stem}.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def _download_and_process(args):
    name, repo, out, tokenizer_path, val_percent, cache = args
    from huggingface_hub import hf_hub_download
    local = hf_hub_download(repo, f"chunk/{name}", repo_type="dataset", cache_dir=cache)
    real = os.path.realpath(local)
    try:
        return process_file(real, out, tokenizer_path, val_percent)
    finally:
        for p in {local, real}:
            try:
                os.remove(p)                       # keep VM disk use to ~1 file per worker
            except OSError:
                pass


def _process(args):
    return process_file(*args)


def write_manifest(out: Path, tokenizer_path: str, val_percent: float) -> dict:
    totals = {s: {t: {"docs": 0, "tokens": 0} for t in TIERS} for s in SPLITS}
    files = 0
    for p in sorted((out / "done").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        files += 1
        for s in SPLITS:
            for t in TIERS:
                for k in ("docs", "tokens"):
                    totals[s][t][k] += r["counts"][s][t][k]
    man = {"format": "uint16 token stream, documents = title\\ncontent<eos>", "dtype": "uint16",
           "tokenizer": str(tokenizer_path), "val_percent": val_percent, "files_done": files,
           "tiers": list(TIERS), "totals": totals,
           "train_tokens": sum(v["tokens"] for v in totals["train"].values()),
           "val_tokens": sum(v["tokens"] for v in totals["val"].values())}
    (out / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--src", type=Path, help="folder with pubmed23n*.jsonl (offline copy)")
    src.add_argument("--hf-repo", default=None, help="e.g. MedRAG/pubmed: download chunk files one by one")
    p.add_argument("--tokenizer", required=True, type=Path, help="MIRIAD model tokenizer.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--val-percent", type=float, default=0.5)
    p.add_argument("--limit-files", type=int, default=0, help="first N chunk files only (trials)")
    p.add_argument("--files", nargs="*", default=None, help="explicit chunk file names")
    p.add_argument("--hf-cache", default=None, help="download cache for --hf-repo (default: <out>/_dl)")
    a = p.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    settings = {"val_percent": a.val_percent, "tokenizer_sha256": hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()}
    sfile = a.out / "settings.json"
    if sfile.is_file():
        old = json.loads(sfile.read_text(encoding="utf-8"))
        if old != settings:
            p.error(f"{a.out} was prepared with {old}; resume with the same --val-percent and tokenizer "
                    "or use a new --out")
    else:
        sfile.write_text(json.dumps(settings), encoding="utf-8")
    if a.src:
        names = sorted(f.name for f in a.src.glob("pubmed23n*.jsonl"))
        if not names:
            p.error(f"no pubmed23n*.jsonl in {a.src}")
    else:
        from huggingface_hub import list_repo_files
        names = sorted(Path(f).name for f in list_repo_files(a.hf_repo, repo_type="dataset")
                       if f.startswith("chunk/") and f.endswith(".jsonl"))
    if a.files:
        names = [n for n in names if n in set(a.files)]
    if a.limit_files:
        names = names[:a.limit_files]
    todo = [n for n in names if not (a.out / "done" / f"{Path(n).stem}.json").is_file()]
    print(json.dumps({"files": len(names), "already_done": len(names) - len(todo), "workers": a.workers}), flush=True)

    if a.src:
        jobs, fn = [(str(a.src / n), str(a.out), str(a.tokenizer), a.val_percent) for n in todo], _process
    else:
        cache = a.hf_cache or str(a.out / "_dl")
        jobs = [(n, a.hf_repo, str(a.out), str(a.tokenizer), a.val_percent, cache) for n in todo]
        fn = _download_and_process

    t0, tokens = time.time(), 0
    if a.workers <= 1:
        results = map(fn, jobs)
    else:
        import multiprocessing as mp
        os.environ["TOKENIZERS_PARALLELISM"] = "false"     # one process per file instead
        pool = mp.get_context("spawn").Pool(a.workers)
        results = pool.imap_unordered(fn, jobs)
    for i, r in enumerate(results, 1):
        tokens += sum(r["counts"][s][t]["tokens"] for s in SPLITS for t in TIERS)
        el = time.time() - t0
        eta = el / i * (len(jobs) - i)
        print(json.dumps({"done": i, "of": len(jobs), "file": r["file"], "tokens_so_far": tokens,
                          "tok_per_sec": int(tokens / max(el, 1e-6)), "eta_min": round(eta / 60, 1)}), flush=True)
        if i % 10 == 0 or i == len(jobs):
            write_manifest(a.out, str(a.tokenizer), a.val_percent)
    if a.workers > 1:
        pool.close()
        pool.join()
    man = write_manifest(a.out, str(a.tokenizer), a.val_percent)
    print(json.dumps({"files_done": man["files_done"], "train_tokens": man["train_tokens"],
                      "val_tokens": man["val_tokens"],
                      "train_tokens_by_tier": {t: v["tokens"] for t, v in man["totals"]["train"].items()}},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
