"""Локальный RAG-контур по корпусу документов data/corpus/ на Qdrant (:memory:)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "promtech_m8"
CHUNK_SIZE = 600
OVERLAP = 150
MIN_SCORE = 0.40


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    if len(text) <= size:
        return [text] if text.strip() else []
    chunks: list[str] = []
    step = size - overlap
    start = 0
    while start < len(text):
        piece = text[start : start + size]
        if piece.strip():
            chunks.append(piece)
        start += step
    return chunks


class CorpusRAG:
    """Семантический поиск по нормативным документам, карточкам и инцидентам."""

    def __init__(self) -> None:
        self.model = SentenceTransformer(MODEL_NAME)
        self.client = QdrantClient(":memory:")
        self._build_index()

    def _build_index(self) -> None:
        dim = self.model.get_embedding_dimension()
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

        points: list[PointStruct] = []
        texts: list[str] = []
        payloads: list[dict] = []

        for path in sorted(CORPUS_DIR.glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
            doc_id = doc["doc_id"]
            doc_type = doc.get("type", "")
            title = doc.get("title", "")
            for rec_no, rec in enumerate(doc.get("records", [])):
                section = rec.get("section") or ""
                page = rec.get("page")
                for chunk_no, piece in enumerate(_chunk_text(rec.get("text", ""))):
                    texts.append(piece)
                    payloads.append({
                        "doc_id": doc_id,
                        "type": doc_type,
                        "title": title,
                        "section": section,
                        "page": page,
                        "chunk_no": chunk_no,
                        "rec_no": rec_no,
                        "text": piece,
                    })

        if not texts:
            return

        vectors = self.model.encode(texts, show_progress_bar=False)
        for idx, (vec, payload) in enumerate(zip(vectors, payloads)):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec.tolist(),
                    payload=payload,
                )
            )
        self.client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)

    def search(self, question: str, top_k: int = 4) -> dict:
        """Возвращает релевантные фрагменты и список источников."""
        vec = self.model.encode(question, show_progress_bar=False).tolist()
        hits = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=vec,
            limit=top_k,
        ).points

        best_score = float(hits[0].score) if hits else 0.0
        if not hits or best_score < MIN_SCORE:
            return {
                "found": False,
                "best_score": round(best_score, 4),
                "sources": [],
                "fragments": [],
                "note": "Релевантных документов в корпусе не найдено.",
            }

        fragments = []
        sources = []
        for h in hits:
            if h.score < MIN_SCORE:
                continue
            p = h.payload
            loc = f"стр. {p['page']}" if p.get("page") is not None else (p.get("section") or "—")
            doc_id = p["doc_id"]
            if doc_id not in sources:
                sources.append(doc_id)
            fragments.append({
                "doc_id": doc_id,
                "type": p["type"],
                "where": loc,
                "score": round(float(h.score), 4),
                "text": p["text"],
            })

        return {
            "found": True,
            "best_score": round(best_score, 4),
            "sources": sources,
            "fragments": fragments,
        }
