"""
AgriSarthi AI — Vector Store Service
Supports FAISS (local) and Pinecone (cloud). Fully config-driven.
"""
from __future__ import annotations
import os
import pickle
from typing import List, Optional, Dict, Any

import numpy as np

from app.core.config import settings
from app.core.logger import get_logger
from app.schemas.schemas import ChunkSchema, KnowledgeChunk

logger = get_logger(__name__)


class EmbeddingService:
    """BGE embeddings — model loaded from config, not hardcoded."""

    def __init__(self):
        self._model = None

    async def initialize(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(
                settings.EMBEDDING_MODEL,
                device=settings.EMBEDDING_DEVICE,
            )
            logger.info(f"Embedding model loaded: {settings.EMBEDDING_MODEL} (dim={self.get_dimension()})")
        except Exception as e:
            logger.warning(f"Embedding model not loaded (will use mock): {e}")

    def get_dimension(self) -> int:
        """
        Return actual embedding dimension — detected from loaded model,
        never hardcoded. Falls back to name-based heuristic if model
        isn't loaded yet.
        """
        if self._model is not None:
            return self._model.get_sentence_embedding_dimension()
        # Name-based fallback (covers standard BGE variants)
        name = settings.EMBEDDING_MODEL.lower()
        if "large" in name:
            return 1024
        if "small" in name:
            return 512
        return 768  # base default

    async def embed(self, texts: List[str]) -> np.ndarray:
        if self._model is None:
            dim = self.get_dimension()
            return np.random.rand(len(texts), dim).astype(np.float32)
        return self._model.encode(
            texts,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    async def embed_single(self, text: str) -> np.ndarray:
        result = await self.embed([text])
        return result[0]


def _resolve_index_path(index_path: str) -> str:
    """
    Always return a clean absolute path for the FAISS index.
    Relative paths resolve relative to backend/ — NOT the CWD.
    Uses os.path.normpath to eliminate ./ and mixed slashes on Windows.
    """
    if os.path.isabs(index_path):
        return os.path.normpath(index_path)
    # this file: backend/app/services/rag/vector_store.py → backend/ is 4 levels up
    backend_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    return os.path.normpath(os.path.join(backend_dir, index_path))


class FAISSStore:
    """FAISS vector store with metadata sidecar."""

    def __init__(self, index_path: str, embedding_dim: int):
        self.index_path = _resolve_index_path(index_path)
        self.meta_path = self.index_path + "_meta.pkl"
        self.embedding_dim = embedding_dim  # passed in — never hardcoded here
        self._index = None
        self._metadata: List[Dict[str, Any]] = []

    async def initialize(self):
        import faiss
        if os.path.exists(self.index_path):
            self._index = faiss.read_index(self.index_path)
            with open(self.meta_path, "rb") as f:
                self._metadata = pickle.load(f)
            logger.info(
                f"FAISS index loaded: {self._index.ntotal} vectors "
                f"(dim={self._index.d}) from {self.index_path}"
            )
        else:
            parent_dir = os.path.dirname(self.index_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            self._index = faiss.IndexFlatIP(self.embedding_dim)
            logger.info(
                f"FAISS: new empty index created "
                f"(dim={self.embedding_dim}) at {self.index_path}"
            )

    async def upsert(self, chunk: ChunkSchema, vector: np.ndarray):
        import faiss
        vec = vector.reshape(1, -1).astype(np.float32)
        # Guard: if dim mismatch somehow, log clearly instead of silent AssertionError
        if vec.shape[1] != self._index.d:
            raise ValueError(
                f"Vector dim mismatch: got {vec.shape[1]}, "
                f"index expects {self._index.d}. "
                f"Check EMBEDDING_MODEL in .env matches the loaded model."
            )
        self._index.add(vec)
        self._metadata.append(chunk.model_dump(exclude={"embedding_vector"}))
        faiss.write_index(self._index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self._metadata, f)

    async def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Dict[str, Any]]:
        if self._index.ntotal == 0:
            return []
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(
            query_vector.reshape(1, -1).astype(np.float32), k
        )
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self._metadata[idx].copy()
            meta["_vector_score"] = float(score)
            results.append(meta)
        return results

    def get_all_disease_labels(self) -> Dict[str, str]:
        taxonomy = {}
        for meta in self._metadata:
            for alias in meta.get("disease_aliases", []):
                taxonomy[alias] = meta["pest_or_disease"]
            taxonomy[meta["pest_or_disease"]] = meta["pest_or_disease"]
        return taxonomy


class PineconeStore:
    """Pinecone vector store adapter."""

    def __init__(self):
        self._index = None

    async def initialize(self):
        try:
            from pinecone import Pinecone
            pc = Pinecone(api_key=settings.PINECONE_API_KEY)
            self._index = pc.Index(settings.PINECONE_INDEX_NAME)
            logger.info(f"Pinecone index connected: {settings.PINECONE_INDEX_NAME}")
        except Exception as e:
            logger.error(f"Pinecone initialization failed: {e}")
            raise

    async def upsert(self, chunk: ChunkSchema, vector: np.ndarray):
        meta = chunk.model_dump(exclude={"embedding_vector", "advisory_text_native"})
        self._index.upsert(vectors=[(chunk.chunk_id, vector.tolist(), meta)])

    async def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Dict[str, Any]]:
        result = self._index.query(vector=query_vector.tolist(), top_k=top_k, include_metadata=True)
        results = []
        for match in result.matches:
            meta = match.metadata.copy()
            meta["_vector_score"] = float(match.score)
            results.append(meta)
        return results

    def get_all_disease_labels(self) -> Dict[str, str]:
        return {}


class VectorStoreService:
    """Unified vector store interface. Backend selected from config."""

    def __init__(self):
        self.embedder = EmbeddingService()
        self._store = None
        self._backend = settings.VECTOR_DB_TYPE

    async def initialize(self):
        await self.embedder.initialize()
        dim = self.embedder.get_dimension()
        logger.info(f"Embedding dimension: {dim}")
        if self._backend == "pinecone":
            self._store = PineconeStore()
        else:
            # Pass actual dimension to FAISSStore — no hardcoding
            self._store = FAISSStore(settings.FAISS_INDEX_PATH, embedding_dim=dim)
        await self._store.initialize()

    async def ingest_chunk(self, chunk: ChunkSchema):
        vector = await self.embedder.embed_single(chunk.embedding_text)
        chunk.embedding_vector = vector.tolist()
        await self._store.upsert(chunk, vector)

    async def search(self, query_text: str, top_k: int = None) -> List[Dict[str, Any]]:
        k = top_k or settings.RAG_TOP_K_CHUNKS
        query_vector = await self.embedder.embed_single(query_text)
        return await self._store.search(query_vector, top_k=k * 2)

    def get_disease_taxonomy(self) -> Dict[str, str]:
        return self._store.get_all_disease_labels()