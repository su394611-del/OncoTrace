"""Synthetic unit fixtures only. These DO NOT evaluate medical competence."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

from qa_tester.config import ModelConfig
from qa_tester.model import MixtralLM
from qa_tester.engine import MedicalQAEngine, ModelSetupError, SYSTEM_PROMPT, resolve_artifacts
from qa_tester.__main__ import lexical_f1, main


class FakeByteTokenizer:
    # Independent deterministic byte encoding fixture to avoid external tokenizer downloads.
    def token_to_id(self, name):
        return {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}.get(name)

    def encode(self, text):
        return SimpleNamespace(ids=[4 + v for v in text.encode('utf-8')])

    def decode(self, ids, skip_special_tokens=True):
        return bytes([x - 4 for x in ids if 4 <= x < 260]).decode('utf-8', errors='replace')


@pytest.fixture()
def sample_dir(tmp_path):
    cfg = ModelConfig(vocab_size=260, hidden_size=16, num_layers=1, num_heads=4,
                      num_kv_heads=2, intermediate_size=32, num_experts=2,
                      top_k=1, max_seq_len=1024)
    torch.manual_seed(11)
    model = MixtralLM(cfg)
    (tmp_path / 'model_config.json').write_text(json.dumps(cfg.to_dict()), encoding='utf-8')
    (tmp_path / 'tokenizer.json').write_text('{}', encoding='utf-8')
    torch.save({'model': model.state_dict(), 'step': 2}, tmp_path / 'model.pt')
    return tmp_path


def test_sft_prompt_is_exact_header(sample_dir):
    engine = MedicalQAEngine(MixtralLM(ModelConfig.from_json(sample_dir / 'model_config.json')),
                             FakeByteTokenizer(), torch.device('cpu'))
    assert engine.build_prompt('What do kidneys do?') == (
        f'### System:\n{SYSTEM_PROMPT}\n\n### User:\nWhat do kidneys do?\n\n### Assistant:\n'
    )


def test_safe_weight_load_and_qa(sample_dir, monkeypatch):
    monkeypatch.setattr('qa_tester.engine.check_tokenizer', lambda *args: FakeByteTokenizer())
    engine = MedicalQAEngine.from_directory(sample_dir, 'cpu')
    out = engine.answer('What is insulin?', max_new_tokens=4, temperature=0)
    assert 0 <= out.output_tokens <= 4
    assert out.prompt_tokens > 10
    assert out.duration_seconds >= 0
    assert out.stop_reason in ('eos', 'max_new_tokens')


def test_past_cache_matches_full_forward(sample_dir):
    cfg = ModelConfig.from_json(sample_dir / 'model_config.json')
    torch.manual_seed(7)
    model = MixtralLM(cfg).eval()
    x = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    with torch.inference_mode():
        full = model(x)['logits']
        a = model(x[:, :2], offset=0, use_cache=True)
        b = model(x[:, 2:], offset=2, past_key_values=a['past_key_values'], use_cache=True)
    assert torch.allclose(full[:, 2:], b['logits'], rtol=1e-4, atol=1e-5)


def test_no_silent_random_fallback(tmp_path):
    (tmp_path / 'tokenizer.json').write_text('{}')
    (tmp_path / 'model_config.json').write_text('{}')
    with pytest.raises(ModelSetupError, match='No supported checkpoint'):
        resolve_artifacts(tmp_path)


def test_incorrect_checkpoint_is_rejected(sample_dir, monkeypatch):
    monkeypatch.setattr('qa_tester.engine.check_tokenizer', lambda *args: FakeByteTokenizer())
    torch.save({'model': {'embed.weight': torch.randn(2, 4)}}, sample_dir / 'model.pt')
    with pytest.raises(ModelSetupError, match='does not match'):
        MedicalQAEngine.from_directory(sample_dir, 'cpu')


def test_batch_outputs_jsonl_and_csv(sample_dir, monkeypatch, tmp_path):
    monkeypatch.setattr('qa_tester.engine.check_tokenizer', lambda *args: FakeByteTokenizer())
    questions = tmp_path / 'questions.jsonl'
    questions.write_text(json.dumps({'id':'q1','question':'What is the heart?', 'reference_answer':'Heart pumps blood.'})+'\n')
    output = tmp_path / 'results' / 'sample.jsonl'
    status = main(['batch','--model-dir',str(sample_dir),'--questions',str(questions),
                   '--output',str(output),'--device','cpu','--max-new-tokens','3'])
    assert status == 0
    assert output.is_file()
    assert output.with_suffix('.csv').is_file()
    assert json.loads(output.read_text().splitlines()[0])['status'] == 'generated'


def test_lexical_overlap_is_diagnostic():
    assert lexical_f1('blood has oxygen', 'oxygen in blood') > 0
    assert lexical_f1('', 'reference') == 0
