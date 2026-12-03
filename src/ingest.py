"""Load policy documents and split them into overlapping chunks with metadata."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


def load_documents(folder: str | Path) -> dict[str, str]:
    folder = Path(folder)
    docs = {}
    for p in sorted(folder.glob("*.md")):
        lines = p.read_text(encoding="utf-8").splitlines()
        docs[p.name] = "\n".join(l for l in lines if not l.startswith("#"))  # drop markdown headings
    return docs


def chunk_text(text: str, chunk_size: int = 40, overlap: int = 10) -> list[str]:
    """Split text into word windows of `chunk_size` words with `overlap` words shared
    between neighbours, so a sentence cut at a boundary still appears whole in one chunk."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(folder: str | Path, chunk_size: int = 40, overlap: int = 10) -> list[Chunk]:
    chunks = []
    for name, text in load_documents(folder).items():
        for i, piece in enumerate(chunk_text(text, chunk_size, overlap)):
            chunks.append(Chunk(chunk_id=f"{name}#{i}", source=name, text=piece))
    return chunks
