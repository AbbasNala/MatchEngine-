"""FAISS-backed persistent vector store for investor thesis profiles."""

import json
from pathlib import Path

import numpy as np
import faiss

from app.schemas import InvestorProfile
from app.services.llm_client import BaseLLMClient


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def investor_to_embedding_text(inv: InvestorProfile) -> str:
    """Format an investor profile into rich text for semantic embedding."""
    return (
        f"{inv.name} ({inv.firm_type}) | Stages: {', '.join(inv.stages)} | "
        f"Sectors: {', '.join(inv.sectors)} | Geographies: {', '.join(inv.geographies)} | "
        f"Thesis: {inv.thesis}"
    )


class InvestorVectorStore:
    """Manages FAISS IndexFlatIP for investor theses and JSON metadata."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.index_dir / "index.faiss"
        self._data_path = self.index_dir / "investors.json"
        self._meta_path = self.index_dir / "meta.json"

    def is_initialized(self) -> bool:
        """Return True if an investor FAISS index already exists on disk."""
        return self._index_path.exists() and self._data_path.exists() and self._meta_path.exists()

    def get_meta(self) -> dict:
        if not self._meta_path.exists():
            return {}
        return json.loads(self._meta_path.read_text(encoding="utf-8"))

    def list_investors(self) -> list[InvestorProfile]:
        if not self._data_path.exists():
            return []
        raw = json.loads(self._data_path.read_text(encoding="utf-8"))
        return [InvestorProfile.model_validate(item) for item in raw]

    def rebuild_index(self, investors: list[InvestorProfile], llm_client: BaseLLMClient) -> None:
        """Embed all investor profiles and persist a fresh FAISS index."""
        if not investors:
            raise ValueError("Cannot build FAISS index from empty investor list.")
        texts = [investor_to_embedding_text(inv) for inv in investors]
        embeddings = _l2_normalize(llm_client.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"))
        dim = int(embeddings.shape[1])

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        faiss.write_index(index, str(self._index_path))
        self._data_path.write_text(
            json.dumps([inv.model_dump() for inv in investors], indent=2),
            encoding="utf-8",
        )
        self._meta_path.write_text(
            json.dumps({"dim": dim, "mode": llm_client.mode, "count": len(investors)}, indent=2),
            encoding="utf-8",
        )

    def upsert_investor(self, investor: InvestorProfile, llm_client: BaseLLMClient) -> list[InvestorProfile]:
        """Add or update an investor profile and rebuild the FAISS index."""
        existing = [inv for inv in self.list_investors() if inv.investor_id != investor.investor_id]
        existing.append(investor)
        self.rebuild_index(existing, llm_client)
        return existing

    def search_all(self, query_embedding: np.ndarray) -> list[tuple[InvestorProfile, float]]:
        """Score all indexed investors by cosine similarity against the startup query."""
        if not self.is_initialized():
            return []
        index = faiss.read_index(str(self._index_path))
        investors = self.list_investors()
        q = _l2_normalize(query_embedding)
        if q.shape[1] != index.d:
            raise ValueError(
                f"Query embedding dim ({q.shape[1]}) != index dim ({index.d}). Rebuild index with matching mode."
            )

        k = len(investors)
        scores, indices = index.search(q, k)
        results: list[tuple[InvestorProfile, float]] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(investors):
                sim = float(max(0.0, min(1.0, raw_score)))
                results.append((investors[idx], round(sim, 4)))
        return results
