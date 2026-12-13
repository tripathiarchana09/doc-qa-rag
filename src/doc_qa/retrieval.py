from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DOCS = Path("sample_docs")
DEFAULT_TOP_K = 3


@dataclass(frozen=True)
class Chunk:
    source: str
    number: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}#{self.number}"


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def split_text(text: str, size: int = 120, overlap: int = 24) -> Iterator[str]:
    if not 0 <= overlap < size:
        raise ValueError("chunk size must be positive and overlap must be smaller")
    words = text.split()
    for start in range(0, len(words), size - overlap):
        end = start + size
        yield " ".join(words[start:end])
        if end >= len(words):
            break


def ingest(directory: Path = DEFAULT_DOCS) -> list[Chunk]:
    return [
        Chunk(path.name, number, chunk)
        for path in sorted(directory.iterdir())
        if not path.is_symlink() and path.is_file()
        and path.suffix.lower() in {".md", ".txt"}
        for number, chunk in enumerate(
            split_text(path.read_text(encoding="utf-8-sig")), start=1
        )
    ]


class DocumentIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self._vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"
        )
        analyze = self._vectorizer.build_analyzer()
        self._chunks = [chunk for chunk in chunks if analyze(chunk.text)]
        self._matrix = (
            self._vectorizer.fit_transform(chunk.text for chunk in self._chunks)
            if self._chunks
            else None
        )

    def search(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[SearchHit]:
        if top_k < 1:
            raise ValueError("top_k must be at least one")
        if not question.strip():
            raise ValueError("question must not be blank")
        if self._matrix is None:
            return []
        query = self._vectorizer.transform([question])
        scores = cosine_similarity(query, self._matrix).ravel()
        ranked = sorted(range(len(scores)), key=lambda index: -scores[index])
        return [
            SearchHit(self._chunks[index], min(float(scores[index]), 1.0))
            for index in ranked[:top_k]
            if scores[index] > 0
        ]
