"""Build a cancer-vaccine research curriculum from MIRIAD-5.8M for full-parameter SFT (no LoRA).

Every MIRIAD Q&A is assigned to one tier (first match wins):

  A  cancer_vaccine     cancer + vaccine/neoantigen/dendritic-cell/oncolytic/tumour-antigen terms
  B  cancer_immunology  cancer + immunotherapy/checkpoint/CAR-T/tumour-immune terms
  C  vaccinology        vaccines, immunisation, adjuvants, T-cell priming (non-cancer)
  D  oncology           other cancer Q&As (specialty Oncology or cancer terms)
  E  replay             everything else (general medicine, kept to prevent forgetting)

Approximate MIRIAD-wide counts (extrapolated from shard 0): A ~11k, B ~65k,
C ~75k, D ~800k, E ~4.9M.

The output is a three-pass curriculum written in order, so training ends on the target domain:
  pass 1  A + B + C (all), D sampled (--oncology-fraction), E sampled (--replay-fraction)
  pass 2  A + B again
  pass 3  A again
Layout matches MIRIAD (data/train-*.parquet), plus subset_manifest.json, which
full_sft_miriad.py uses to verify the subset. The trainer's paper-level validation
split (seed 42, 2%) is unchanged, so held-out papers never enter training.
cancer_vaccine_eval.py measures each tier on those held-out papers.

  python MIRIAD_5_8M_Full_Parameter_SFT/build_cancer_vaccine_miriad.py \
      --data-dir datasets/miriad-5.8M --out datasets/miriad-cancer-vaccine
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

CANCER = re.compile(
    r"\b(cancers?|tumou?rs?|carcinoma\w*|adenocarcinoma\w*|lymphoma\w*|leuka?emi\w*|melanoma\w*|"
    r"sarcoma\w*|metasta\w*|oncolog\w*|neoplas\w*|chemotherap\w*|radiotherap\w*|chemoradi\w*|"
    r"glioma\w*|glioblastoma\w*|myeloma\w*|malignan\w*|\w+blastoma\w*|mesothelioma\w*|"
    r"myelodysplastic|carcinogen\w*|tumorigen\w*|brca[12]?|her2)\b", re.I)
VACCINE = re.compile(
    r"\b(vaccin\w*|neoantigen\w*|neo-antigen\w*|tumou?r[- ]associated antigen\w*|tumou?r[- ]specific antigen\w*|"
    r"tumou?r antigen\w*|cancer[- ]testis antigen\w*|dendritic[- ]cell\w*|oncolytic\w*|sipuleucel\w*|"
    r"talimogene|t-vec|peptide vaccin\w*|mrna vaccin\w*|immunogenic cell death|antigen[- ]presenting cell\w*)\b", re.I)
IMMUNO = re.compile(
    r"\b(immunotherap\w*|immune checkpoint\w*|checkpoint inhibit\w*|pd-1|pd-l1|ctla-4|car[- ]?t|"
    r"tumou?r[- ]infiltrating lymphocyte\w*|tils?|tumou?r microenvironment|immune evasion|"
    r"anti-?tumou?r immun\w*|cytotoxic t|cd8\+?|nivolumab|pembrolizumab|ipilimumab|atezolizumab|"
    r"durvalumab|adoptive cell|bispecific|intravesical bcg|bcg (?:therapy|instillation|immunotherapy))\b", re.I)
VACCINOLOGY = re.compile(
    r"\b(vaccin\w*|immuni[sz]ation\w*|vaccine adjuvant\w*|adjuvanted|alum adjuvant|immunogenicity|seroconversion|"
    r"booster (?:dose|vaccin\w*|shot)\w*|"
    r"antibody titre\w*|antibody titer\w*|t[- ]cell (?:response|priming|immunity))\b", re.I)
KEEP_COLUMNS = ["qa_id", "paper_id", "question", "answer", "paper_title", "paper_url", "year", "venue", "specialty"]
TIERS = ("cancer_vaccine", "cancer_immunology", "vaccinology", "oncology", "replay")


def classify(row: dict) -> str:
    text = f"{row.get('question') or ''} {row.get('paper_title') or ''}"
    cancer = (str(row.get("specialty") or "").strip().lower() == "oncology") or bool(CANCER.search(text))
    if cancer and VACCINE.search(text):
        return "cancer_vaccine"
    if cancer and IMMUNO.search(text):
        return "cancer_immunology"
    if VACCINOLOGY.search(text):
        return "vaccinology"
    if cancer:
        return "oncology"
    return "replay"


def _keep(row: dict, fraction: float, seed: int, salt: str) -> bool:
    if fraction >= 1:
        return True
    if fraction <= 0:
        return False
    key = str(row.get("qa_id") or row.get("question") or "")
    digest = hashlib.blake2b(f"{salt}:{seed}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64 < fraction


def build(data_dir: Path, out: Path, *, oncology_fraction: float = 0.35, replay_fraction: float = 0.03,
          vaccine_passes: int = 3, immunology_passes: int = 2, rows_per_shard: int = 100_000,
          seed: int = 42, limit_shards: int = 0) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sources = sorted((data_dir / "data").glob("train-*.parquet"))
    if not sources:
        raise FileNotFoundError(f"No MIRIAD shards in {data_dir / 'data'}")
    if limit_shards:
        sources = sources[:limit_shards]
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} is not empty")
    (out / "data").mkdir(parents=True)
    tmp = out / "tiers"
    tmp.mkdir()

    # Pass over MIRIAD once; spool each tier to its own temporary parquet files.
    writers, counts = {}, {t: 0 for t in TIERS}
    source_rows = 0
    schema_cols = None
    for src in sources:
        pf = pq.ParquetFile(src)
        cols = [c for c in KEEP_COLUMNS if c in pf.schema_arrow.names]
        schema_cols = schema_cols or cols
        for batch in pf.iter_batches(columns=cols, batch_size=8192):
            groups = {t: [] for t in TIERS}
            for row in batch.to_pylist():
                source_rows += 1
                tier = classify(row)
                if tier == "oncology" and not _keep(row, oncology_fraction, seed, "onc"):
                    continue
                if tier == "replay" and not _keep(row, replay_fraction, seed, "replay"):
                    continue
                row = {c: row.get(c) for c in cols}
                row["tier"] = tier
                groups[tier].append(row)
            for tier, rows in groups.items():
                if not rows:
                    continue
                table = pa.Table.from_pylist(rows)
                if tier not in writers:
                    writers[tier] = pq.ParquetWriter(tmp / f"{tier}.parquet", table.schema, compression="zstd")
                writers[tier].write_table(table.cast(writers[tier].schema))
                counts[tier] += len(rows)
        print(f"[cancer-vaccine] {src.name}: " + ", ".join(f"{t}={counts[t]:,}" for t in TIERS), flush=True)
    for w in writers.values():
        w.close()

    # Curriculum: pass 1 (broad) -> pass 2 (immunology + vaccine) -> pass 3 (vaccine core).
    plan = [("pass1", TIERS)]
    for p in range(2, max(vaccine_passes, immunology_passes) + 1):
        tiers = tuple(t for t, n in (("cancer_vaccine", vaccine_passes), ("cancer_immunology", immunology_passes))
                      if p <= n)
        plan.append((f"pass{p}", tiers))
    parts, buffer, written, per_pass = [], [], 0, {}

    def flush():
        nonlocal buffer, written
        if buffer:
            path = out / "data" / f"part-{len(parts):05d}.parquet"
            pq.write_table(pa.Table.from_pylist(buffer), path, compression="zstd")
            parts.append(path)
            written += len(buffer)
            buffer = []

    import random
    for name, tiers in plan:
        rows = []
        for tier in tiers:
            if counts[tier]:
                rows.extend(pq.read_table(tmp / f"{tier}.parquet").to_pylist())
        random.Random(f"{seed}:{name}").shuffle(rows)       # mix tiers within a pass
        per_pass[name] = {"tiers": list(tiers), "rows": len(rows)}
        for row in rows:
            buffer.append(row)
            if len(buffer) >= rows_per_shard:
                flush()
        flush()                                              # passes never share a shard
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    total = len(parts)
    for i, path in enumerate(parts):
        path.rename(out / "data" / f"train-{i:05d}-of-{total:05d}.parquet")
    manifest = {"name": "miriad-cancer-vaccine", "rows": written, "shards": total,
                "source": str(data_dir), "source_shards": len(sources), "source_rows": source_rows,
                "unique_rows_by_tier": counts, "curriculum": per_pass,
                "oncology_fraction": oncology_fraction, "replay_fraction": replay_fraction,
                "seed": seed, "classifier": "build_cancer_vaccine_miriad.classify"}
    (out / "subset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, type=Path, help="full MIRIAD folder (contains data/)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--oncology-fraction", type=float, default=0.35)
    p.add_argument("--replay-fraction", type=float, default=0.03)
    p.add_argument("--vaccine-passes", type=int, default=3)
    p.add_argument("--immunology-passes", type=int, default=2)
    p.add_argument("--rows-per-shard", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-shards", type=int, default=0, help="smoke test: only read the first N shards")
    a = p.parse_args(argv)
    print(json.dumps(build(a.data_dir, a.out, oncology_fraction=a.oncology_fraction,
                           replay_fraction=a.replay_fraction, vaccine_passes=a.vaccine_passes,
                           immunology_passes=a.immunology_passes, rows_per_shard=a.rows_per_shard,
                           seed=a.seed, limit_shards=a.limit_shards), indent=2))


if __name__ == "__main__":
    main()
