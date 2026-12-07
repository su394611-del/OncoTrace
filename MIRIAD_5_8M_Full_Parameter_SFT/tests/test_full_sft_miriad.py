import importlib.util
from pathlib import Path
from types import SimpleNamespace
import torch

FILE = Path(__file__).resolve().parents[1] / 'full_sft_miriad.py'
spec=importlib.util.spec_from_file_location('miriad_full',FILE)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class ByteTok:
    def token_to_id(self,x):
        return {'<bos>':2,'<eos>':3}.get(x)
    def encode(self,x):
        return SimpleNamespace(ids=[4+b for b in x.encode('utf8')])

def test_prompt_masking_and_eos():
    x,y,trunc=m.tokenize_qa(ByteTok(),'What does insulin do?', 'It helps regulate glucose.',192)
    assert len(x)==len(y)
    assert y[-1].item()==3
    assert (y == -100).sum().item() > 20
    assert int((y!=-100).sum())==len(ByteTok().encode('It helps regulate glucose.').ids)+1
    assert trunc is False

def test_long_answer_truncation():
    x,y,trunc=m.tokenize_qa(ByteTok(),'Heart?', 'A'*500,64)
    assert trunc is True
    assert len(x)<=64
    assert y[-1].item()==3
    assert (y!=-100).sum().item()>=1

def test_group_disjoint():
    a={'paper_id':'same','qa_id':'x','question':'heart'}
    b={'paper_id':'same','qa_id':'y','question':'kidney'}
    assert m.paper_is_validation(a,42,2) == m.paper_is_validation(b,42,2)
    assert m.paper_is_validation(a,42,2) == m.paper_is_validation(a,42,2)

def test_tensor_optimizer_copy_not_mutating_live():
    param=torch.nn.Parameter(torch.ones(2))
    opt=torch.optim.AdamW([param],lr=0.01)
    (param**2).sum().backward();opt.step()
    detached=m.optimizer_on_cpu(opt)
    detached['state'][0]['exp_avg'].zero_()
    assert torch.any(opt.state[param]['exp_avg'] != 0)

def test_no_untrained_rows():
    assert m.tokenize_qa(ByteTok(),'','yes',128) is None
    assert m.tokenize_qa(ByteTok(),'yes','',128) is None


def test_training_resume_matches_uninterrupted(tmp_path, monkeypatch):
    import random
    import sys
    from types import ModuleType

    import pyarrow as pa
    import pyarrow.parquet as pq
    from safetensors.torch import load_file

    source = tmp_path / "source"
    source.mkdir()
    (source / "tokenizer.json").write_text("{}")
    (source / "model_config.json").write_text("{}")
    paths = [tmp_path / "part-0.parquet", tmp_path / "part-1.parquet"]
    for shard, path in enumerate(paths):
        ids = range(shard * 10, (shard + 1) * 10)
        pq.write_table(pa.table({
            "qa_id": [str(i) for i in ids],
            "paper_id": [str(i) for i in ids],
            "question": ["Question " + str(i) for i in ids],
            "answer": ["" if i == 11 else "Answer " + str(i) for i in ids],
        }), path, row_group_size=3)

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.1))

        def forward(self, tokens, labels):
            values = labels[labels != -100].float() / 100
            prediction = self.weight * (torch.rand_like(values) + random.random())
            loss = (prediction - values).square().mean()
            return {"loss": loss, "ce_loss": loss}

    def open_model(path, device):
        model = TinyModel()
        if path != source:
            model.load_state_dict(load_file(path / "model.safetensors"))
        return SimpleNamespace(model=model, tokenizer=ByteTok(), device=torch.device(device),
                               cfg=SimpleNamespace(max_seq_len=64))

    engine = ModuleType("qa_tester.engine")
    engine.MedicalQAEngine = SimpleNamespace(from_directory=open_model)
    engine.resolve_artifacts = lambda path: (path, path / "model_config.json",
                                             path / "tokenizer.json", None)
    monkeypatch.setitem(sys.modules, "qa_tester.engine", engine)
    monkeypatch.setattr(m.sys, "path", list(m.sys.path))
    monkeypatch.setattr(m, "verify_dataset",
                        lambda _: (paths, {"rows": 20, "parquet_shards": 2}))
    monkeypatch.setattr(m, "paper_is_validation", lambda row, *_: row["qa_id"] == "7")
    monkeypatch.setattr(m, "collect_validation", lambda *_: [])
    monkeypatch.setattr(m, "mean_validation_ce", lambda *_: 1.0)
    observed = []
    record = m.record_training_rows

    def track_rows(bitmap, ids):
        observed.extend(ids)
        return record(bitmap, ids)

    monkeypatch.setattr(m, "record_training_rows", track_rows)

    def run(name, max_steps=0, resume=None):
        out = tmp_path / name
        m.train(SimpleNamespace(project=tmp_path, model_dir=source, data_dir=tmp_path,
                                out=out, resume=resume, device="cpu", seq_len=64,
                                amp=False, seed=42, lr=0.01, weight_decay=0.0,
                                shuffle_buffer=5, val_percent=2, grad_accum=2, batch_size=2,
                                warmup_steps=2, max_steps=max_steps, epochs=2,
                                eval_samples=1, eval_every=100, log_every=100,
                                save_every=2, keep_last=2, grad_clip=1.0,
                                allow_resume_change=[]))
        return sorted(out.glob("step_*"))[-1]

    uninterrupted = run("uninterrupted")
    expected = observed[:]
    observed.clear()
    # The first stop leaves unread Parquet rows. The second stops while draining
    # the shuffle buffer at the end of the first epoch.
    checkpoint = run("resumed", max_steps=1)
    checkpoint = run("resumed", max_steps=4, resume=checkpoint)
    resumed = run("resumed", resume=checkpoint)

    assert observed == expected
    eligible = set(range(20)) - {7, 11}
    assert set(expected[:18]) == set(expected[18:]) == eligible
    full_state = torch.load(uninterrupted / "optimizer.pt", weights_only=True)
    resumed_state = torch.load(resumed / "optimizer.pt", weights_only=True)
    assert resumed_state["state"] == full_state["state"]
    assert resumed_state["state"]["unique_train_examples_seen"] == 18
    assert resumed_state["state"]["train_examples_seen"] == 36
    assert resumed_state["data_progress"] == full_state["data_progress"]
    torch.testing.assert_close(resumed_state["optimizer"], full_state["optimizer"],
                               rtol=0, atol=0)
    torch.testing.assert_close(load_file(resumed / "model.safetensors")["weight"],
                               load_file(uninterrupted / "model.safetensors")["weight"],
                               rtol=0, atol=0)
