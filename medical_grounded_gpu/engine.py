"""Retrieve answers from a small, curated reference set on CPU or CUDA."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch


def norm(text: str) -> str:
    """Lowercase, strip punctuation, and stem common English inflections."""
    return " ".join(_stem(t) for t in re.findall(r"[^\W_]+", text.casefold()))


def _stem(word: str) -> str:
    """Minimal suffix-stripping stemmer for common inflections."""
    if word == "generally":
        return "general"
    if len(word) > 4 and word.endswith("ies") and word not in {"species", "series"}:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "as")):
        return word[:-1]
    return word


# Question framing carries little topic information. Keep negation and quantities.
_FILLER = frozenset(
    "a an the what why how is are does do did in of for and to with by have "
    "human body generally main primary important role function purpose".split()
)
_FILLER_STEMMED = frozenset(_stem(w) for w in _FILLER)


class LexicalCudaEncoder:
    """TF-IDF encoder with L2-normalised vectors.  Cosine similarity is in [0, 1]."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.vocab: dict[str, int] = {}
        self.idf: torch.Tensor | None = None
        self.index_tensor: torch.Tensor | None = None

    @staticmethod
    def terms(text: str) -> set[str]:
        """Content terms: stem then strip filler."""
        return {t for t in norm(text).split() if t not in _FILLER_STEMMED}

    def fit(self, texts: list[str]) -> None:
        frequencies = Counter(term for text in texts for term in self.terms(text))
        self.vocab = {term: i for i, term in enumerate(sorted(frequencies))}
        self.idf = torch.tensor(
            [1 + math.log((1 + len(texts)) / (1 + frequencies[t])) for t in self.vocab],
            dtype=torch.float32,
            device=self.device,
        )
        self.index_tensor = torch.stack([self.encode(text) for text in texts])

    def encode(self, text: str) -> torch.Tensor:
        vector = torch.zeros(len(self.vocab), device=self.device, dtype=torch.float32)
        ids = [self.vocab[t] for t in self.terms(text) if t in self.vocab]
        if ids:
            vector[ids] = self.idf[ids]
        return torch.nn.functional.normalize(vector, dim=0)


@dataclass(frozen=True)
class _Result:
    status: str
    topic_id: str | None = None
    source_url: str | None = None
    answer: str | None = None


class GroundedMedicalQA:
    """Retrieval-only grounded QA.

    Scoring: L2-normalised TF-IDF cosine similarity in [0, 1].
    A hit requires ``score >= min_score`` AND ``score >= 2 x second_best``.
    """

    def __init__(
        self,
        knowledge: list[dict],
        encoder: LexicalCudaEncoder,
        device: str = "cpu",
        min_score: float = 0.44,
    ) -> None:
        self.knowledge = list(knowledge)
        if not self.knowledge:
            raise ValueError("The knowledge collection is empty")
        self.min_score = min_score

        # Work on a copy so callers can reuse the same encoder instance.
        enc = LexicalCudaEncoder(encoder.device)
        enc.vocab = dict(encoder.vocab)
        enc.idf = encoder.idf.clone() if encoder.idf is not None else None
        self.encoder = enc

        prompts: list[str] = []
        self.templates: list[tuple[int, set[str], set[str]]] = []
        for i, fact in enumerate(self.knowledge):
            variants = [fact["question"], *fact.get("aliases", [])]
            # Required = intersection of all variant term sets + explicit required_terms.
            # Intersection ensures only truly shared subject terms are mandatory,
            # so paraphrases that drop question-specific framing words still match.
            # Explicit required_terms add non-negotiable keywords (e.g. "chambers").
            variant_terms = [self.encoder.terms(p) for p in variants]
            required: set[str] = set.intersection(*variant_terms) if variant_terms else set()
            for term in fact.get("required_terms", []):
                required |= self.encoder.terms(term)
            for supported in variant_terms:
                self.templates.append((i, supported, required))
            prompts.extend(variants)

        enc.fit(prompts)

        # Rebuild template term sets with the now-populated vocabulary.
        for idx, (topic, _old, required) in enumerate(self.templates):
            self.templates[idx] = (topic, self.encoder.terms(prompts[idx]), required)

        self.index_tensor = enc.index_tensor.to(device)

    def ask(self, question: str) -> _Result:
        terms = self.encoder.terms(question)
        if not terms:
            return _Result("abstain")
        q_vec = self.encoder.encode(question).to(self.index_tensor)
        scores = (self.index_tensor @ q_vec).tolist()
        by_topic: dict[int, float] = {}
        for score, (topic, supported, required) in zip(scores, self.templates):
            if required <= terms <= supported:
                by_topic[topic] = max(score, by_topic.get(topic, 0.0))
        ranked = sorted(by_topic, key=by_topic.get, reverse=True)
        if not ranked or by_topic[ranked[0]] < self.min_score:
            return _Result("abstain")
        if len(ranked) > 1 and by_topic[ranked[0]] < 2 * by_topic[ranked[1]]:
            return _Result("abstain")
        hit = self.knowledge[ranked[0]]
        return _Result("reference_answer", hit["id"], hit["source_url"], hit["answer"])


def load_knowledge(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("Expected a JSON array of reference facts")
    return data
