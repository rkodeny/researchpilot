
import json
import hashlib
from pathlib import Path

import faiss

STORE_DIR = Path("storage")


def get_document_id(pdf_path: str) -> str:
    """Generate a unique ID based on the PDF's contents."""

    sha256 = hashlib.sha256()

    with open(pdf_path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


def save_vector_store(index, chunks: list[dict], document_id: str) -> None:
    """Save one document's FAISS index and metadata."""

    document_dir = STORE_DIR / document_id
    document_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(document_dir / "index.faiss"))

    with (document_dir / "chunks.json").open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)


def load_vector_store(document_id: str):
    """Load one document's FAISS index and metadata."""

    document_dir = STORE_DIR / document_id
    index_path = document_dir / "index.faiss"
    metadata_path = document_dir / "chunks.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Vector store not found.")

    index = faiss.read_index(str(index_path))

    with metadata_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata are inconsistent.")

    return index, chunks


def list_document_ids() -> list[str]:
    """List all document IDs in the vector store."""

    if not STORE_DIR.exists():
        return []

    return [
        folder.name
        for folder in STORE_DIR.iterdir()
        if folder.is_dir()
        and (folder / "index.faiss").exists() 
        and (folder / "chunks.json").exists()
    ]