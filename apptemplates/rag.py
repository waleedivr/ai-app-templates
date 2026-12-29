"""A small retrieval-augmented generation pipeline, no vector database.

Four steps, each readable on its own:

1. :func:`load_documents` reads ``.md`` / ``.txt`` files from a folder.
2. :func:`chunk_text` cuts them into overlapping passages.
3. :func:`embed` turns a passage into a fixed-size vector (signed feature
   hashing over word tokens, so it is deterministic across runs and needs no
   model download).
4. :class:`VectorIndex` ranks passages by cosine similarity; :func:`answer`
   feeds the best passages to the model, or answers extractively when the
   mock provider is in use.

That is enough for policy docs, manuals and knowledge bases of a few thousand
passages. Swap :func:`embed` for a real embedding API when you outgrow it.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from .llm import LLM, Message

DIMENSIONS = 512
MAX_CHARS = 600
OVERLAP_SENTENCES = 1

_WORD = re.compile(r"[0-9a-z\u0600-\u06FF]+", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?\u061F])\s+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "if", "in", "is", "it", "its", "of", "on", "or", "our",
    "that", "the", "their", "then", "there", "these", "this", "to", "was", "we",
    "what", "when", "where", "which", "who", "why", "will", "with", "you", "your",
    "في", "من", "على", "إلى", "عن", "ما", "هل", "هو", "هي", "مع", "أو",
}


def tokens(text: str) -> List[str]:
    return [t.lower() for t in _WORD.findall(text)]


def _content_tokens(text: str) -> List[str]:
    return [t for t in tokens(text) if len(t) > 1 and t not in STOPWORDS]


def embed(text: str, dimensions: int = DIMENSIONS) -> List[float]:
    """Deterministic signed feature hashing, L2-normalised."""
    vector = [0.0] * dimensions
    for token in _content_tokens(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "big")
        index = raw % dimensions
        sign = 1.0 if raw >> 63 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


@dataclass
class Chunk:
    text: str
    source: str
    position: int
    vector: List[float] = field(default_factory=list)


@dataclass
class Hit:
    chunk: Chunk
    score: float


def load_documents(folder: str | Path) -> List[Tuple[str, str]]:
    """Return ``[(name, text), ...]`` for every readable document."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"no such folder: {root}")
    documents: List[Tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".md", ".txt") or not path.is_file():
            continue
        documents.append((str(path.relative_to(root)), path.read_text(encoding="utf-8")))
    return documents


def chunk_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_SENTENCES) -> List[str]:
    """Split on blank lines, then sentences, then merge up to ``max_chars``."""
    pieces: List[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        sentences = [s.strip() for s in _SENTENCE.split(paragraph) if s.strip()]
        buffer = ""
        for sentence in sentences:
            if not buffer:
                buffer = sentence
            elif len(buffer) + 1 + len(sentence) <= max_chars:
                buffer = f"{buffer} {sentence}"
            else:
                pieces.append(buffer)
                buffer = sentence
        if buffer:
            pieces.append(buffer)

    merged: List[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 2 + len(piece) <= max_chars:
            current = f"{current}\n\n{piece}"
        else:
            merged.append(current)
            current = piece
    if current:
        merged.append(current)

    if overlap and len(merged) > 1:
        overlapped = [merged[0]]
        for previous, current in zip(merged, merged[1:]):
            tail = _SENTENCE.split(previous)[-1].strip()
            overlapped.append(f"{tail}\n\n{current}" if tail else current)
        return overlapped
    return merged


class VectorIndex:
    """In-memory index over chunks. Rebuild it whenever documents change."""

    def __init__(self, chunks: Optional[Iterable[Chunk]] = None) -> None:
        self.chunks: List[Chunk] = list(chunks or [])

    @classmethod
    def from_documents(cls, documents: Iterable[Tuple[str, str]]) -> "VectorIndex":
        index = cls()
        for name, text in documents:
            for position, piece in enumerate(chunk_text(text)):
                index.chunks.append(Chunk(piece, name, position, embed(piece)))
        return index

    @classmethod
    def from_folder(cls, folder: str | Path) -> "VectorIndex":
        return cls.from_documents(load_documents(folder))

    def add(self, text: str, source: str) -> None:
        self.chunks.append(Chunk(text, source, len(self.chunks), embed(text)))

    def search(self, query: str, k: int = 3) -> List[Hit]:
        query_vector = embed(query)
        scored = [
            Hit(chunk, cosine(query_vector, chunk.vector or embed(chunk.text)))
            for chunk in self.chunks
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return [hit for hit in scored[:k] if hit.score > 0]

    def __len__(self) -> int:
        return len(self.chunks)


def _sentences(passage: str) -> List[str]:
    """Body sentences only: markdown headings are labels, not answers."""
    body: List[str] = []
    for line in passage.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        body.append(line)
    return [s.strip() for s in _SENTENCE.split(" ".join(body)) if len(s.strip()) >= 12]


DURATION = re.compile(
    r"\b\d+\s*(?:-|to)?\s*\d*\s*(?:business\s+)?(?:day|days|week|weeks|hour|hours|month|months)\b",
    re.IGNORECASE,
)
MONEY_QUESTION = re.compile(r"how much|price|cost|fee|charge|refund|سعر|تكلفة", re.IGNORECASE)
MONEY = re.compile(r"\d[\d,.]*\s?(?:EGP|USD|EUR|SAR|AED)|\$\d|€\d|£\d", re.IGNORECASE)
DURATION_QUESTION = re.compile(r"how long|when|deadline|متى|كم يوم|كم تستغرق", re.IGNORECASE)


def _best_sentence(question: str, passage: str) -> str:
    """Keyword overlap, plus a cue for the kind of answer the question wants.

    A question that asks "how long" prefers a sentence carrying a duration; a
    question about price prefers one carrying an amount. On a tie the shorter
    sentence wins, because short sentences are usually the direct answer.
    """
    wanted = set(_content_tokens(question))
    wants_duration = bool(DURATION_QUESTION.search(question))
    wants_money = bool(MONEY_QUESTION.search(question))
    best, best_key = "", (-1.0, 0)
    for sentence in _sentences(passage):
        overlap = len(wanted & set(_content_tokens(sentence)))
        score = float(overlap * 2)
        if wants_duration and DURATION.search(sentence):
            score += 2.0
        if wants_money and MONEY.search(sentence):
            score += 1.5
        key = (score, -len(sentence))
        if key > best_key:
            best, best_key = sentence, key
    return best or passage.strip()


SYSTEM_PROMPT = (
    "Answer the question using only the numbered context passages. "
    "If the answer is not in them, say that the documents do not cover it. "
    "Cite the passage number you used, like [2]."
)


def build_prompt(question: str, hits: Sequence[Hit]) -> str:
    context = "\n\n".join(
        f"[{i}] ({hit.chunk.source})\n{hit.chunk.text}" for i, hit in enumerate(hits, 1)
    )
    return f"Context passages:\n{context}\n\nQuestion: {question}"


def answer(question: str, index: VectorIndex, llm: LLM, k: int = 3) -> dict:
    """Retrieve, then answer. Returns text plus the passages it used."""
    hits = index.search(question, k)
    sources = [
        {"source": hit.chunk.source, "position": hit.chunk.position, "score": round(hit.score, 3)}
        for hit in hits
    ]
    if not hits:
        return {
            "answer": "The documents do not cover that question.",
            "sources": [],
            "provider": llm.name,
        }
    if llm.is_mock:
        # Extractive answer: the most relevant sentence, with its citation.
        best = hits[0]
        sentence = _best_sentence(question, best.chunk.text)
        return {
            "answer": f"{sentence} [{1}]",
            "sources": sources,
            "provider": llm.name,
            "mode": "extractive",
        }
    messages = [
        Message("system", SYSTEM_PROMPT),
        Message("user", build_prompt(question, hits)),
    ]
    return {"answer": llm.complete(messages), "sources": sources, "provider": llm.name}
