"""
Vector store operations using FAISS with non-HuggingFace embeddings.
Supported providers: hashing (default), gemini, openai.
"""
import hashlib
import os
import re
import shutil
from typing import Dict, List, Optional, Tuple
import httpx
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from loguru import logger

from app.config import settings

TR_FOLD = str.maketrans("çğıİöşüÇĞÖŞÜ", "cgiiosucgosu")


def _fold_turkish(text: str) -> str:
    return (text or "").lower().translate(TR_FOLD)


def _redact_key(message: str) -> str:
    return re.sub(r"([?&]key=)[^&\s'\"]+", r"\1REDACTED", message or "")


def _metadata_matches_filter(metadata: Dict, flt: Dict) -> bool:
    if not flt:
        return True
    meta = metadata or {}
    for key, value in flt.items():
        if key == "site_id":
            actual = meta.get("site_id", meta.get("siteId"))
        else:
            actual = meta.get(key)
        if actual is None or str(actual) != str(value):
            return False
    return True


class GeminiEmbeddings(Embeddings):
    """Embeddings client using Google's Gemini REST API (no HF dependency)."""

    def __init__(self, model: str, api_key: str):
        clean_model = (model or "gemini-embedding-001").strip()
        self.model = clean_model if clean_model.startswith("models/") else f"models/{clean_model}"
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
    """Zero-dependency local embeddings with Turkish folding + word + char n-gram hashing."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _add_feature(self, vec: np.ndarray, feature: str, weight: float = 1.0) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest, "little") % self.dim
        sign = 1.0 if (digest[-1] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def _embed_one(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        normalized = _fold_turkish(text)
        tokens = re.findall(r"\w+", normalized, flags=re.UNICODE)
        for tok in tokens:
            self._add_feature(vec, f"w:{tok}", weight=1.5)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    self._add_feature(vec, f"c:{tok[i:i+3]}", weight=0.4)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_one(text)


class VectorStore:
    """FAISS vector store backed by HashingEmbeddings, Gemini, or OpenAI."""

    def __init__(self):
        self.embeddings: Optional[Embeddings] = None
        self.vector_store: Optional[FAISS] = None
        self._initialized = False
        self.index_path = os.path.join(settings.CHROMA_PERSIST_DIR, "faiss_index")

    def _build_embeddings(self) -> Embeddings:
        provider = (getattr(settings, "EMBEDDINGS_PROVIDER", "") or "hashing").lower().strip()
        model_name = (getattr(settings, "EMBEDDINGS_MODEL", "") or "hashing").strip()

        if provider == "hashing":
            logger.info("Initializing HashingEmbeddings (zero external API)")
            return HashingEmbeddings(dim=768)

        if provider == "gemini":
            api_key = (os.getenv("GEMINI_API_KEY") or getattr(settings, "GEMINI_API_KEY", "") or "").strip()
            if api_key:
                gemini_model = model_name if model_name.startswith("gemini-") else "gemini-embedding-001"
                logger.info(f"Initializing Gemini embeddings: {gemini_model}")
                return GeminiEmbeddings(model=gemini_model, api_key=api_key)
            logger.warning("GEMINI_API_KEY missing; falling back to HashingEmbeddings")
            return HashingEmbeddings(dim=768)

        if provider == "openai":
            from langchain_openai import OpenAIEmbeddings
            api_key = (os.getenv("OPENAI_API_KEY") or getattr(settings, "OPENAI_API_KEY", "") or "").strip()
            if not api_key:
                raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings")
            openai_model = model_name if model_name != "hashing" else "text-embedding-3-small"
            logger.info(f"Initializing OpenAI embeddings: {openai_model}")
            return OpenAIEmbeddings(model=openai_model, api_key=api_key)

        logger.warning(f"Embeddings provider '{provider}' falling back to HashingEmbeddings")
        return HashingEmbeddings(dim=768)

    def _expected_dim(self) -> Optional[int]:
        if isinstance(self.embeddings, HashingEmbeddings):
            return self.embeddings.dim
        return None

    def _get_mongo_db(self):
        try:
            from app.database import mongodb as mongo_mod
            if hasattr(mongo_mod, "get_database"):
                return mongo_mod.get_database()
            if hasattr(mongo_mod, "db") and mongo_mod.db is not None:
                return mongo_mod.db
        except Exception as e:
            logger.debug(f"MongoDB helper unavailable during VectorStore init: {e}")
        return None

    def _rehydrate_from_mongodb_if_empty(self) -> int:
        """Rebuild FAISS vectors from stored MongoDB chunks if local index is empty."""
        db = self._get_mongo_db()
        if db is None:
            return 0

        docs_to_add: List[Document] = []
        try:
            for col_name in ("document_chunks", "chunks", "documents"):
                col = db[col_name]
                cursor = col.find({}, limit=5000)
                for row in cursor:
                    text = (
                        row.get("text")
                        or row.get("content")
                        or row.get("chunk_text")
                        or row.get("page_content")
                        or ""
                    )
                    if not isinstance(text, str) or not text.strip():
                        continue
                    meta = dict(row.get("metadata") or {})
                    if "site_id" not in meta and row.get("site_id"):
                        meta["site_id"] = str(row["site_id"])
                    if "doc_id" not in meta and row.get("doc_id"):
                        meta["doc_id"] = str(row["doc_id"])
                    if "filename" not in meta and row.get("filename"):
                        meta["filename"] = str(row["filename"])
                    docs_to_add.append(Document(page_content=text.strip(), metadata=meta))
                if docs_to_add:
                    logger.info(f"Rehydrating FAISS from MongoDB '{col_name}' ({len(docs_to_add)} chunks)")
                    break
        except Exception as e:
            logger.warning(f"MongoDB FAISS rehydration skipped: {_redact_key(str(e))}")
            return 0

        if not docs_to_add or self.vector_store is None:
            return 0

        self.vector_store.add_documents(docs_to_add)
        self._save_index()
        return len(docs_to_add)

    def initialize(self):
        if self._initialized:
            return
        try:
            os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
            self.embeddings = self._build_embeddings()
            rebuilt = False

            if os.path.exists(self.index_path):
                logger.info("Loading existing FAISS index...")
                try:
                    loaded = FAISS.load_local(
                        self.index_path,
                        self.embeddings,
                        allow_dangerous_deserialization=True,
                    )
                    expected = self._expected_dim()
                    if expected is not None and loaded.index.d != expected:
                        logger.warning(
                            f"FAISS dimension mismatch (index={loaded.index.d}, expected={expected}); rebuilding"
                        )
                        self._rebuild_index()
                        rebuilt = True
                    else:
                        self.vector_store = loaded
                except Exception as e:
                    logger.warning(f"FAISS load mismatch ({_redact_key(str(e))}); rebuilding fresh index")
                    self._rebuild_index()
                    rebuilt = True
            else:
                self._rebuild_index()
                rebuilt = True

            current_total = self.vector_store.index.ntotal if self.vector_store else 0
            if rebuilt or current_total <= 1:
                restored = self._rehydrate_from_mongodb_if_empty()
                if restored:
                    logger.info(f"FAISS rehydrated with {restored} chunks from MongoDB")

            self._initialized = True
            final_total = self.vector_store.index.ntotal if self.vector_store else 0
            logger.info(f"Vector store initialized successfully (ntotal={final_total})")
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {_redact_key(str(e))}")
            raise

    def _rebuild_index(self):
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

    def similarity_search_with_score(
        self,
        query: str,
        k: int = None,
        filter: Dict = None,
    ) -> List[Tuple[Document, float]]:
        if not self._initialized:
            self.initialize()
        k = k or settings.RETRIEVAL_K
        total = self.vector_store.index.ntotal if self.vector_store else 0
        fetch_k = min(max(k * 8, 24), total) if (filter and total > 0) else k
        try:
            results = self.vector_store.similarity_search_with_score(query, k=fetch_k)
            if filter:
                results = [
                    (doc, score)
                    for doc, score in results
                    if _metadata_matches_filter(doc.metadata, filter)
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
