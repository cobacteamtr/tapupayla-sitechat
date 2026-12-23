"""
Vector store operations using FAISS with non-HuggingFace embeddings.
Supported providers: gemini, openai, hashing (fallback).
"""
import hashlib
import os
import re
from typing import List, Dict, Optional
import numpy as np
import httpx
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from loguru import logger

from app.config import settings


def _redact_key(message: str) -> str:
    return re.sub(r"([?&]key=)[^&\s'\"]+", r"\1REDACTED", message or "")


class GeminiEmbeddings(Embeddings):
    """Embeddings client using Google's Gemini REST API (no HF dependency)."""

    def __init__(self, model: str, api_key: str):
        self.model = model if model.startswith("models/") else f"models/{model}"
        self.api_key = api_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    def _embed_one(self, text: str) -> List[float]:
        url = f"{self.base_url}/{self.model}:embedContent"
        payload = {
            "model": self.model,
            "content": {"parts": [{"text": text}]},
        }
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, params={"key": self.api_key}, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            raise RuntimeError(f"Gemini embeddings HTTP {status} for {self.model}") from None
        except Exception as e:
            raise RuntimeError(_redact_key(str(e))) from None

        values = data["embedding"]["values"]
        arr = np.asarray(values, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return arr.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_one(text)


class HashingEmbeddings(Embeddings):
    """Zero-dependency fallback embeddings for Turkish/English keyword+n-gram matching."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed_one(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"\w+", (text or "").lower())
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_one(text)


class VectorStore:
    """FAISS vector store with Gemini/OpenAI/Hashing embeddings."""

    def __init__(self):
        self.embeddings: Optional[Embeddings] = None
        self.vector_store: Optional[FAISS] = None
        self._initialized = False
        self.index_path = os.path.join(settings.CHROMA_PERSIST_DIR, "faiss_index")

    def _build_embeddings(self) -> Embeddings:
        provider = (getattr(settings, "EMBEDDINGS_PROVIDER", "") or "hashing").lower().strip()
        model_name = (getattr(settings, "EMBEDDINGS_MODEL", "") or "gemini-embedding-001").strip()

        if provider == "hashing":
            logger.info("Initializing HashingEmbeddings (no external API)")
            return HashingEmbeddings()

        if provider == "gemini":
            api_key = (os.getenv("GEMINI_API_KEY") or getattr(settings, "GEMINI_API_KEY", "") or "").strip()
            if api_key:
                logger.info(f"Initializing Gemini embeddings: {model_name}")
                return GeminiEmbeddings(model=model_name, api_key=api_key)
            logger.warning("GEMINI_API_KEY missing; falling back to HashingEmbeddings")
            return HashingEmbeddings()

        if provider == "openai":
            from langchain_openai import OpenAIEmbeddings
            api_key = (os.getenv("OPENAI_API_KEY") or getattr(settings, "OPENAI_API_KEY", "") or "").strip()
            if not api_key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings")
            logger.info(f"Initializing OpenAI embeddings: {model_name}")
            return OpenAIEmbeddings(model=model_name, api_key=api_key)

        logger.warning(f"Embeddings provider '{provider}' not supported without HF; using HashingEmbeddings")
        return HashingEmbeddings()

    def initialize(self):
        if self._initialized:
            return
        try:
            os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
            self.embeddings = self._build_embeddings()

            if os.path.exists(self.index_path):
                logger.info("Loading existing FAISS index...")
                try:
                    self.vector_store = FAISS.load_local(
                        self.index_path,
                        self.embeddings,
                        allow_dangerous_deserialization=True,
                    )
                except Exception as e:
                    logger.warning(f"FAISS load mismatch ({_redact_key(str(e))}); rebuilding fresh index")
                    self._rebuild_index()
            else:
                self._rebuild_index()

            self._initialized = True
            logger.info("Vector store initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {_redact_key(str(e))}")
            raise

    def _rebuild_index(self):
        import shutil
        if os.path.exists(self.index_path):
            shutil.rmtree(self.index_path, ignore_errors=True)
        self.vector_store = FAISS.from_texts(
            ["Initial document"],
            self.embeddings,
            metadatas=[{"source": "init"}],
        )
        self._save_index()

    def _save_index(self):
        if self.vector_store:
            self.vector_store.save_local(self.index_path)

    def add_documents(self, documents: List[Document]) -> List[str]:
        if not self._initialized:
            self.initialize()
        if not documents:
            return []
        try:
            ids = self.vector_store.add_documents(documents)
            self._save_index()
            logger.info(f"Added {len(documents)} documents to vector store")
            return ids
        except Exception as e:
            logger.error(f"Failed to add documents: {_redact_key(str(e))}")
            raise

    def similarity_search(self, query: str, k: int = None, filter: Dict = None) -> List[Document]:
        return [doc for doc, _ in self.similarity_search_with_score(query, k=k, filter=filter)]

    def similarity_search_with_score(self, query: str, k: int = None, filter: Dict = None) -> List[tuple]:
        if not self._initialized:
            self.initialize()
        k = k or settings.RETRIEVAL_K
        fetch_k = k * 4 if filter else k
        try:
            results = self.vector_store.similarity_search_with_score(query, k=fetch_k)
            if filter:
                results = [
                    (doc, score)
                    for doc, score in results
                    if all(doc.metadata.get(key) == value for key, value in filter.items())
                ]
            return results[:k]
        except Exception as e:
            logger.error(f"Similarity search with score failed: {_redact_key(str(e))}")
            return []

    def delete_by_metadata(self, filter: Dict) -> bool:
        if not self._initialized:
            self.initialize()
        logger.warning("FAISS delete_by_metadata is not fully supported, skipping")
        return False

    def clear_collection(self):
        if not self._initialized:
            self.initialize()
        self._rebuild_index()
        logger.info("Cleared vector store collection")

    def get_collection_stats(self) -> Dict:
        if not self._initialized:
            self.initialize()
        try:
            count = self.vector_store.index.ntotal if self.vector_store else 0
            return {"name": "faiss_index", "count": count}
        except Exception:
            return {"name": "faiss_index", "count": 0}


_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
        _vector_store.initialize()
    return _vector_store
