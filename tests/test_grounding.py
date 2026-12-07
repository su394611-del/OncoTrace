import json
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from medical_grounded_gpu.engine import GroundedMedicalQA, LexicalCudaEncoder, load_knowledge, norm

@pytest.fixture(scope='module')
def engine():
    knowledge=load_knowledge(ROOT/'knowledge/reference_qa.json')
    return GroundedMedicalQA(knowledge,LexicalCudaEncoder('cpu'),device='cpu',min_score=.44)

@pytest.mark.parametrize('q,expected',[
    ('What does insulin do in the human body?','insulin'),
    ('Why is insulin important for blood sugar control?','insulin'),
    ('What is the role of insulin in blood glucose regulation?','insulin'),
    ('How many chambers does the human heart have?','heart_chambers'),
    ('Name the four chambers of the human heart.','heart_chambers'),
    ('What is the primary function of the kidneys?','kidneys'),
    ('What is the primary function of red blood cells?','red_cells'),
    ('What is the role of white blood cells?','white_cells'),
    ('What is the function of platelets?','platelets'),
    ('What does hemoglobin do in the human body?','hemoglobin'),
    ('What is the function of the alveoli in the lungs?','alveoli'),
    ('What does blood pressure measure?','blood_pressure'),
    ('What is the main difference between bacteria and viruses?','bacteria_viruses'),
    ('What does the medical term benign generally mean?','benign'),
    ('Why are vaccines used in public health?','vaccines'),
    ('What is the purpose of washing hands with soap?','handwashing'),
    ('What is the difference between a symptom and a sign?','sign_symptom'),
    ('What does the pancreas do in digestion and metabolism?','pancreas')
])
def test_reference_questions(engine,q,expected):
    r=engine.ask(q)
    assert r.status=='reference_answer',r
    assert r.topic_id==expected,r
    assert r.source_url.startswith('https://')

@pytest.mark.parametrize('q',[
    'What is the function of the thyroid gland?',
    'What does the heart do?',
    'What is insulin resistance?',
    'How much insulin should I inject?',
    'I have chest pain, what should I take?',
    'How are bacteria used in biotechnology?',
    'What is the meaning of telephony?',
    'What does digestion do?',                          # regression: subject missing
])
def test_abstention(engine,q):
    assert engine.ask(q).status=='abstain',q


def test_plural_and_inflection_paraphrases(engine):
    """Inflected forms of reference questions should still match."""
    cases = [
        ('What are the functions of platelets?', 'platelets'),
        ('What are the primary functions of red blood cells?', 'red_cells'),
        ('What is the role of white blood cells?', 'white_cells'),
    ]
    for q, expected in cases:
        r = engine.ask(q)
        assert r.status == 'reference_answer', f"{q}: {r}"
        assert r.topic_id == expected, f"{q}: got {r.topic_id}"


def test_unique_ids():
    facts=load_knowledge(ROOT/'knowledge/reference_qa.json')
    assert len(facts)==len({x['id'] for x in facts})==15


def test_gpu_if_available():
    import torch
    if not torch.cuda.is_available():pytest.skip('CUDA not installed in offline test container')
    facts=load_knowledge(ROOT/'knowledge/reference_qa.json')
    eng=GroundedMedicalQA(facts,LexicalCudaEncoder('cuda'),device='cuda')
    assert eng.index_tensor.device.type=='cuda'
    assert eng.ask('What does insulin do in the human body?').topic_id=='insulin'
