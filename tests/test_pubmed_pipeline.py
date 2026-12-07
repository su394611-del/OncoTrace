"""PubMed continued pre-training: tokenisation, packed streams, router stage, 1- and 2-replica runs (CPU)."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pubmed"))
sys.path.insert(0, str(ROOT / "MIRIAD_5_8M_Full_Parameter_SFT"))
import prepare_pubmed as pp  # noqa: E402
import train_pubmed as tp  # noqa: E402
import router_training as rtrain  # noqa: E402
from build_cancer_vaccine_miriad import build  # noqa: E402
from qa_tester.config import ModelConfig  # noqa: E402
from qa_tester.model import MixtralLM  # noqa: E402
from qa_tester.medsparse_wrapper import PRESETS, MedSparseGQASlidingMoEWrapper, WrapperSpec  # noqa: E402

TITLES = ["dendritic cell vaccine in glioma", "nivolumab in melanoma", "measles vaccine immunogenicity",
          "pancreatic cancer prognosis", "asthma management in children"]
BODY = "the study reports results of the trial and the outcome was measured in patients ."
QS = ["how does a dendritic cell vaccine work in glioma ?", "what does nivolumab do in melanoma ?",
      "is the measles vaccine effective ?", "what is the prognosis of pancreatic cancer ?", "how is asthma managed ?"]
ANS = "the answer is based on the study ."
SYS = ("### System : User : Assistant : Provide accurate educational medical information , "
       "and acknowledge uncertainty .")


def _tokenizer(path, words):
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<bos>", "<eos>"] + sorted(words))}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))
    return len(vocab)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pubmed")
    words = set(" ".join(TITLES + [BODY] + QS + [ANS, SYS]).split())
    (tmp / "base").mkdir()
    vocab = _tokenizer(tmp / "base" / "tokenizer.json", words)
    torch.manual_seed(0)
    base = MixtralLM(ModelConfig(vocab_size=vocab + 8, hidden_size=32, num_layers=2, num_heads=4, num_kv_heads=2,
                                 intermediate_size=32, num_experts=4, top_k=2, max_seq_len=256))
    from safetensors.torch import save_file
    (tmp / "miriad_model").mkdir()
    save_file({k: v.contiguous() for k, v in base.state_dict().items()}, str(tmp / "miriad_model" / "model.safetensors"))
    (tmp / "miriad_model" / "config.json").write_text(json.dumps(base.cfg.to_dict()))
    (tmp / "miriad_model" / "tokenizer.json").write_bytes((tmp / "base" / "tokenizer.json").read_bytes())
    spec = WrapperSpec.from_dict(dict(PRESETS["pubmed"].to_dict(), max_seq_len=512,
                                      sliding={"sliding_window": 64, "global_every": 2, "sinks": True, "sink_init": -3.0},
                                      moe={"granularity": 4, "shared_expert_size": 16, "bias_rate": 1e-3, "z_loss": 1e-3}))
    spec.to_json(tmp / "spec.json")

    chunk = tmp / "chunk"
    chunk.mkdir()
    for f in range(3):
        with open(chunk / f"pubmed23n{f + 1:04d}.jsonl", "w") as fh:
            for i in range(300):
                t = TITLES[i % 5]
                fh.write(json.dumps({"id": f"{f}_{i}", "PMID": f * 1000 + i, "title": t, "content": BODY,
                                     "contents": t + ". " + BODY}) + "\n")
    pp.main(["--src", str(chunk), "--tokenizer", str(tmp / "base" / "tokenizer.json"), "--out", str(tmp / "tok"),
             "--workers", "1", "--val-percent", "10"])

    src = tmp / "miriad"
    (src / "data").mkdir(parents=True)
    for s in range(2):
        rows = [{"qa_id": f"{s}-{i}", "paper_id": f"p{s}-{i % 60}", "question": QS[i % 5], "answer": ANS,
                 "paper_title": "", "paper_url": "u", "year": 2020, "venue": "v", "specialty": "x"} for i in range(300)]
        pq.write_table(pa.Table.from_pylist(rows), src / "data" / f"train-{s:05d}-of-00064.parquet")
    build(src, tmp / "cv", oncology_fraction=1.0, replay_fraction=1.0, rows_per_shard=300)
    return tmp


def test_prepare_tiers_split_and_resume(setup):
    man = json.loads((setup / "tok" / "manifest.json").read_text())
    tr = man["totals"]["train"]
    assert man["files_done"] == 3 and man["val_tokens"] > 0
    assert tr["cancer_vaccine"]["docs"] and tr["cancer_immunology"]["docs"] and tr["oncology"]["docs"]
    assert tr["vaccinology"]["docs"] and tr["general"]["docs"]
    f = setup / "tok" / "train" / "general" / "pubmed23n0001.bin"
    arr = np.fromfile(f, dtype=np.uint16)
    eos = json.loads((setup / "base" / "tokenizer.json").read_text())["model"]["vocab"]["<eos>"]
    docs = json.loads((setup / "tok" / "done" / "pubmed23n0001.json").read_text())["counts"]["train"]["general"]["docs"]
    assert arr[-1] == eos and int((arr == eos).sum()) == docs
    pp.main(["--src", str(setup / "chunk"), "--tokenizer", str(setup / "base" / "tokenizer.json"),
             "--out", str(setup / "tok"), "--workers", "1", "--val-percent", "10"])   # resume: nothing redone
    assert json.loads((setup / "tok" / "manifest.json").read_text()) == man
    with pytest.raises(SystemExit):                                       # different split refused
        pp.main(["--src", str(setup / "chunk"), "--tokenizer", str(setup / "base" / "tokenizer.json"),
                 "--out", str(setup / "tok"), "--workers", "1", "--val-percent", "1"])


def test_classifier():
    assert pp.classify_abstract("Neoantigen vaccine in melanoma", "") == "cancer_vaccine"
    assert pp.classify_abstract("PD-1 blockade in lung cancer", "") == "cancer_immunology"
    assert pp.classify_abstract("Breast carcinoma outcomes", "") == "oncology"
    assert pp.classify_abstract("Influenza vaccination coverage", "") == "vaccinology"
    assert pp.classify_abstract("Asthma in children", "") == "general"


def test_tier_stream_reads_across_files(tmp_path):
    a, b = np.arange(5, dtype=np.uint16), np.arange(5, 12, dtype=np.uint16)
    a.tofile(tmp_path / "a.bin"); b.tofile(tmp_path / "b.bin")
    s = tp.TierStream([tmp_path / "a.bin", tmp_path / "b.bin"])
    assert s.tokens == 12 and s.read(3, 6).tolist() == [3, 4, 5, 6, 7, 8]


def test_router_stage_lrs():
    m = MixtralLM(ModelConfig(vocab_size=50, hidden_size=16, num_layers=1, num_heads=2, num_kv_heads=1,
                              intermediate_size=16, num_experts=4, top_k=2, max_seq_len=32))
    opt = rtrain.build_optimizer(m, 1e-3, 0.1)
    stage, _ = rtrain.set_learning_rates(opt, 10, 1000, peak=1e-3, warmup=10, min_ratio=0.1,
                                         router_only_steps=100, router_lr_mult=5, router_lr_mult_after=1)
    lrs = {g["kind"]: g["lr"] for g in opt.param_groups}
    assert stage == "router" and lrs["router"] > 0 and lrs["decay"] == 0 and lrs["no_decay"] == 0
    stage, _ = rtrain.set_learning_rates(opt, 200, 1000, peak=1e-3, warmup=10, min_ratio=0.1,
                                         router_only_steps=100, router_lr_mult=5, router_lr_mult_after=1)
    assert stage == "full" and all(g["lr"] > 0 for g in opt.param_groups)
    assert rtrain.router_stage_steps(500, 40) == 10


def _run(setup, out, extra):
    tp.main(["--wrap-from", str(setup / "miriad_model"), "--spec", str(setup / "spec.json"),
             "--tokens-dir", str(setup / "tok"), "--qa-data-dir", str(setup / "cv"), "--out", str(out),
             "--device", "cpu", "--per-device-batch", "4", "--seq-len", "48", "--qa-batch", "4", "--qa-seq-len", "64",
             "--max-steps", "16", "--eval-every", "8", "--val-windows", "8", "--qa-val-per-tier", "8",
             "--eval-batch", "2", "--num-workers", "0", "--warmup-steps", "2", "--router-only-steps", "4",
             "--qa-every", "3", "--measure-start", "2", "--measure-steps", "3", "--save-every", "0",
             "--log-every", "2"] + extra)
    return json.loads((out / "run_summary.json").read_text())


def test_train_single_replica_routers_learn(setup):
    out = setup / "run1"
    s = _run(setup, out, [])
    assert s["steps"] == 16 and s["lora"] is False and s["baseline"]["qa_ce"] > 0
    init = MedSparseGQASlidingMoEWrapper  # noqa: F841
    from safetensors.torch import load_file
    a = load_file(str(out / "init_wrapped" / "model.safetensors"))
    b = load_file(str(out / "last" / "model.safetensors"))
    gate = "layers.0.moe.gate.weight"
    # upcycled gate rows start as copies (4 per parent expert) and diverge with router training
    assert torch.equal(a[gate][0], a[gate][1]) and not torch.equal(b[gate][0], b[gate][1])
    cfg = json.loads((out / "last" / "config.json").read_text())
    assert cfg["moe_dispatch"] == "sparse" and cfg["num_shared_experts"] == 1 and cfg["max_seq_len"] == 512


def test_train_two_replicas_gloo(setup):
    s = _run(setup, setup / "run2", ["--num-devices", "2"])
    assert s["steps"] == 16 and s["replicas"] == 2


def test_resume(setup):
    out = setup / "run1"
    tp.main(["--model-dir", str(out / "init_wrapped"), "--tokens-dir", str(setup / "tok"), "--out", str(setup / "run1r"),
             "--resume", str(out / "last"), "--device", "cpu", "--per-device-batch", "4", "--seq-len", "48",
             "--max-steps", "20", "--eval-every", "100", "--val-windows", "4", "--eval-batch", "2",
             "--num-workers", "0", "--save-every", "0", "--log-every", "2", "--qa-every", "0"])
    s = json.loads((setup / "run1r" / "run_summary.json").read_text())
    assert s["steps"] == 20
