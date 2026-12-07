"""TPU trainer (CPU mode): time-budgeted SFT on the curriculum, exports qa_tester-loadable models."""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MIRIAD_5_8M_Full_Parameter_SFT"))
from build_cancer_vaccine_miriad import build  # noqa: E402
import tpu_train_cancer_vaccine as tt  # noqa: E402
from qa_tester.config import ModelConfig  # noqa: E402
from qa_tester.model import MixtralLM  # noqa: E402
from qa_tester.medsparse_wrapper import MedSparseGQASlidingMoEWrapper, SlidingWindowOptions  # noqa: E402


def _tokenizer(path: Path, words):
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<bos>", "<eos>"] + sorted(words))}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))
    return len(vocab)


def test_tpu_trainer_cpu_end_to_end(tmp_path):
    qs = ["how does a dendritic cell vaccine work in glioma ?", "what does nivolumab do in melanoma ?",
          "is the measles vaccine effective ?", "what is the prognosis of pancreatic cancer ?",
          "how is asthma managed ?"]
    ans = "the answer is based on the study ."
    words = set(" ".join(qs + [ans, "### System : User : Assistant : Provide accurate educational medical "
                                     "information , and acknowledge uncertainty ."]).split())
    (tmp_path / "base").mkdir()
    vocab = _tokenizer(tmp_path / "base" / "tokenizer.json", words)
    torch.manual_seed(0)
    base = MixtralLM(ModelConfig(vocab_size=vocab + 8, hidden_size=32, num_layers=2, num_heads=4,
                                 num_kv_heads=2, intermediate_size=32, num_experts=4, top_k=2, max_seq_len=256))
    w = MedSparseGQASlidingMoEWrapper(base, sliding=SlidingWindowOptions(64, 2))
    model_dir = w.save_pretrained(tmp_path / "wrapped", tokenizer_src=tmp_path / "base")

    src = tmp_path / "miriad"
    (src / "data").mkdir(parents=True)
    for s in range(2):
        rows = [{"qa_id": f"{s}-{i}", "paper_id": f"p{s}-{i % 60}", "question": qs[i % 5], "answer": ans,
                 "paper_title": "", "paper_url": "u", "year": 2020, "venue": "v", "specialty": "x"}
                for i in range(400)]
        pq.write_table(pa.Table.from_pylist(rows), src / "data" / f"train-{s:05d}-of-00064.parquet")
    build(src, tmp_path / "cv", oncology_fraction=1.0, replay_fraction=1.0, rows_per_shard=300)

    out = tmp_path / "run"
    tt.main(["--project", str(ROOT), "--model-dir", str(model_dir), "--data-dir", str(tmp_path / "cv"),
             "--out", str(out), "--device", "cpu", "--per-chip-batch", "4", "--seq-len", "64",
             "--max-steps", "12", "--eval-every", "6", "--val-per-tier", "8", "--eval-batch", "2",
             "--num-workers", "0", "--warmup-steps", "2", "--measure-start", "2", "--measure-steps", "3",
             "--save-every", "0", "--log-every", "3"])
    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["steps"] == 12 and summary["lora"] is False
    cfg = json.loads((out / "best" / "config.json").read_text())
    assert cfg["moe_dispatch"] == "sparse" and cfg["attention_mode"] == "hybrid"
    m = MixtralLM(ModelConfig(**cfg))
    from safetensors.torch import load_file
    m.load_state_dict(load_file(str(out / "best" / "model.safetensors")), strict=True)
    assert (out / "last" / "optimizer.pt").is_file()


def test_lr_schedule_and_fixed_batches():
    assert tt.lr_at(0, 100, 10, 1e-4, 0.1) < tt.lr_at(9, 100, 10, 1e-4, 0.1) <= 1e-4
    assert abs(tt.lr_at(100, 100, 10, 1e-4, 0.1) - 1e-5) < 1e-12
    fb = tt.FixedBatches(lambda: [1, 2, 3], n=7, skip=2)
    assert list(fb) == [3, 1, 2, 3, 1] and len(fb) == 5
