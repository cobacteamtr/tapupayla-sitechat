"""
Vector store operations using FAISS with Hugging Face embeddings.
"""
import os
from typing import List, Dict, Optional
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from loguru import logger

from app.config import settings


class RemoteHFEmbeddings(Embeddings):
    """Lightweight remote embeddings client compatible with modern huggingface_hub."""

    def __init__(self, model: str, api_token: Optional[str] = None):
        from huggingface_hub import InferenceClient

        self.model = model
        self.client = InferenceClient(api_key=api_token)

    def _embed(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            result = self.client.feature_extraction(text, model=self.model)
            arr = np.asarray(result, dtype=np.float32)
            # Mean-pool token embeddings if 2D (seq_len, hidden_dim)
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            norm = np.linalg.norm(arr)
            if norm > 0:
                arr = arr / norm
            vectors.append(arr.tolist())
        return vectors

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text])[0]


class VectorStore:
    """FAISS vector store with remote-first Hugging Face embeddings."""

    def __init__(self):
        self.embeddings: Optional[Embeddings] = None
        self.vector_store: Optional[FAISS] = None
        self._initialized = False
        self.index_path = os.path.join(settings.CHROMA_PERSIST_DIR, "faiss_index")

    def _build_embeddings(self) -> Embeddings:
        model_name = settings.EMBEDDINGS_MODEL or "sentence-transformers/all-MiniLM-L6-v2"
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")

        if hf_token:
            logger.info(f"Initializing remote Hugging Face InferenceClient embeddings: {model_name}")
            return RemoteHFEmbeddings(model=model_name, api_token=hf_token)

        logger.warning("No HF token found; falling back to local HuggingFaceEmbeddings")
        from langchain_community.embeddings import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def initialize(self):
        """Initialize the vector store and embeddings."""
        if self._initialized:
            return

        try:
            os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
            self.embeddings = self._build_embeddings()

            if os.path.exists(self.index_path):
                logger.info("Loading existing FAISS index...")
                self.vector_store = FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            else:
                logger.info("Creating new FAISS index...")
                self.vector_store = FAISS.from_texts(
                    ["Initial document"],
                    self.embeddings,
                    metadatas=[{"source": "init"}],
                )
                self._save_index()

            self._initialized = True
            logger.info("Vector store initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise

    def _save_index(self):
        """Save the FAISS index to disk."""
        if self.vector_store:
            self.vector_store.save_local(self.index_path)

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to the vector store."""
        if not self._initialized:
            self.initialize()

        try:
            if not documents:
                return []

            ids = self.vector_store.add_documents(documents)
            self._save_index()
            logger.info(f"Added {len(documents)} documents to vector store")
            return ids
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise

    def similarity_search(
        self,
        query: str,
        k: int = None,
        filter: Dict = None,
    ) -> List[Document]:
        """Search for similar documents."""
        scored = self.similarity_search_with_score(query, k=k, filter=filter)
        return [doc for doc, _ in scored]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = None,
        filter: Dict = None,
    ) -> List[tuple]:
        """Search for similar documents with relevance scores."""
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
            logger.error(f"Similarity search with score failed: {e}")
            return []

    def delete_by_metadata(self, filter: Dict) -> bool:
        """Delete documents by metadata filter."""
        if not self._initialized:
            self.initialize()
        logger.warning("FAISS delete_by_metadata is not fully supported, skipping")
        return False

    def clear_collection(self):
        """Clear all documents from the collection."""
        if not self._initialized:
            self.initialize()

        try:
            if os.path.exists(self.index_path):
                import shutil

                shutil.rmtree(self.index_path, ignore_errors=True)

            self.vector_store = FAISS.from_texts(
                ["Initial document"],
                self.embeddings,
                metadatas=[{"source": "init"}],
            )
            self._save_index()
            logger.info("Cleared vector store collection")
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            raise

    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection."""
        if not self._initialized:
            self.initialize()

        try:
            count = self.vector_store.index.ntotal if self.vector_store else 0
            return {"name": "faiss_index", "count": count}
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {"name": "faiss_index", "count": 0}


# Singleton instance
_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Get or create VectorStore instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
        _vector_store.initialize()
    return _vector_store
