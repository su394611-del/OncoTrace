"""Cancer-vaccine curriculum builder, SFT subset verification and evaluation helpers."""
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MIRIAD_5_8M_Full_Parameter_SFT"))
from build_cancer_vaccine_miriad import build, classify  # noqa: E402
from full_sft_miriad import verify_dataset  # noqa: E402
import cancer_vaccine_eval as ev  # noqa: E402


@pytest.mark.parametrize("q,title,tier", [
    ("How does sipuleucel-T work in prostate cancer?", "", "cancer_vaccine"),
    ("What is the major limitation of oncolytic viruses?", "Oncolytic vaccinia for tumors", "cancer_vaccine"),
    ("Which neoantigens drive T-cell responses in melanoma?", "", "cancer_vaccine"),
    ("How does pembrolizumab affect survival in lung cancer?", "", "cancer_immunology"),
    ("What are the side effects of the rotavirus vaccine?", "", "vaccinology"),
    ("When is adjuvant chemotherapy given in colon cancer?", "", "oncology"),
    ("What are the methods of HPV testing in cervical cancer screening?", "", "oncology"),
    ("What is the first-line treatment of hypertension?", "", "replay"),
])
def test_classifier_tiers(q, title, tier):
    assert classify({"question": q, "paper_title": title}) == tier


def _fake_miriad(root: Path):
    (root / "data").mkdir(parents=True)
    qs = ["How does a dendritic cell vaccine work in glioma?", "What does nivolumab do in melanoma?",
          "Is the measles vaccine effective?", "What is the prognosis of pancreatic cancer?",
          "How is asthma managed?"]
    for s in range(2):
        rows = [{"qa_id": f"{s}-{i}", "paper_id": f"p{s}-{i % 40}", "question": qs[i % 5],
                 "answer": "An answer.", "paper_title": "", "paper_url": "u", "year": 2020,
                 "venue": "v", "specialty": "x", "passage_text": "long"} for i in range(500)]
        pq.write_table(pa.Table.from_pylist(rows), root / "data" / f"train-{s:05d}-of-00064.parquet")


def test_build_curriculum_and_verify(tmp_path):
    _fake_miriad(tmp_path / "src")
    m = build(tmp_path / "src", tmp_path / "out", oncology_fraction=1.0, replay_fraction=0.5, rows_per_shard=150)
    assert m["unique_rows_by_tier"]["cancer_vaccine"] == 200
    assert m["curriculum"]["pass3"]["tiers"] == ["cancer_vaccine"]
    assert m["rows"] == sum(p["rows"] for p in m["curriculum"].values())
    files, report = verify_dataset(tmp_path / "out", expected_rows=m["rows"], expected_shards=m["shards"])
    assert report["verified_complete"] and len(files) == m["shards"]
    last = pq.read_table(files[-1]).to_pylist()
    assert {r["tier"] for r in last} == {"cancer_vaccine"}       # curriculum ends on the target domain
    assert "passage_text" not in pq.ParquetFile(files[0]).schema_arrow.names
    held = ev.held_out_rows(tmp_path / "out", per_tier=1000)
    assert sum(map(len, held.values())) > 0


class _Tok:
    def token_to_id(self, t):
        return {"<bos>": 1, "<eos>": 2}.get(t)

    def encode(self, s):
        class E:
            ids = [3 + (ord(c) % 50) for c in s[:40]]
        return E()


def test_mcq_scoring_runs_and_bounds():
    sys.path.insert(0, str(ROOT))
    from qa_tester.config import ModelConfig
    from qa_tester.model import MixtralLM
    m = MixtralLM(ModelConfig(vocab_size=60, hidden_size=32, num_layers=1, num_heads=4, num_kv_heads=2,
                              intermediate_size=32, num_experts=2, top_k=1, max_seq_len=256)).eval()

    class Engine:
        model, tokenizer, device, cfg = m, _Tok(), torch.device("cpu"), m.cfg
    items = [{"question": "Which is a cancer vaccine?", "options": ["sipuleucel-T", "aspirin", "insulin", "statin"],
              "answer": 0}] * 4
    acc = ev.mcq_accuracy(Engine, items)
    assert acc in (0.0, 100.0)
    assert ev.token_f1("dendritic cells increase", "dendritic cells increase") == 1.0
