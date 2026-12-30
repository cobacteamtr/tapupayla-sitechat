"""
RAG Engine with all best practices:
- Hybrid search (semantic + keyword)
- Query rewriting & affirmation handling
- Document grading
- Conversation memory
- Structured output
- Source citations
- Q&A pair matching (MongoDB + built-in TapuPayla defaults)
- Live tapupayla.com fallback + contact-info guarantee
"""
import asyncio
import re
from typing import List, Dict, Optional, Tuple, AsyncGenerator
from langchain_core.documents import Document
from loguru import logger
import numpy as np

from app.config import settings
from app.database import get_mongodb, get_vector_store
from app.database.vector_store import (
    DEFAULT_CONTACT_EMAIL,
    DEFAULT_CONTACT_PHONE,
    DEFAULT_CONTACT_WHATSAPP,
    format_no_info_with_contact,
    is_tapupayla_query,
    match_qa_pair,
)
from app.services.ollama import get_ollama_service
from app.models.schemas import ChatResponse, SourceDocument


AFFIRMATIVES = {
    "evet", "yes", "olur", "tabii", "tabi", "tamam",
    "lutfen", "lütfen", "sure", "ok", "okay", "نعم", "أجل", "موافق",
}

NO_INFO_MARKERS = (
    "bulunmamaktadır",
    "bulunmamaktadir",
    "bilgi yok",
    "bilgiye sahip değilim",
    "no information",
    "don't have that information",
    "do not have that information",
    "لا تتوفر معلومات",
)


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or not text or len(text) <= max_chars:
        return text or ""
    return text[: max_chars - 1].rstrip() + "…"


class RAGEngine:
    """RAG Engine with production-ready features."""

    QA_MATCH_THRESHOLD = 0.65  # Confidence threshold for using Q&A pair directly

    def __init__(self):
        self.ollama = get_ollama_service()
        self.vector_store = get_vector_store()
        self._qa_cache: Dict[str, List[Dict]] = {}  # Cache Q&A pairs by site_id
        self._qa_embeddings_cache: Dict[str, List[Tuple[str, List[float]]]] = {}

    def _is_contact_affirmation(self, message: str, history: List[Dict]) -> bool:
        cleaned = (message or "").strip().lower().rstrip("!.?،,")
        if cleaned not in AFFIRMATIVES or not history:
            return False
        last_bot = next(
            (m.get("content", "").lower() for m in reversed(history) if m.get("role") == "assistant"),
            "",
        )
        return any(k in last_bot for k in ("iletişim", "iletisim", "destek", "contact", "support", "تواصل"))

    def _format_contact_response(self, message: str) -> str:
        if any(ch in (message or "") for ch in "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"):
            return (
                "بالتأكيد، يمكنك التواصل معنا عبر القنوات التالية:\n"
                f"- واتساب: {DEFAULT_CONTACT_WHATSAPP}\n"
                f"- الهاتف: {DEFAULT_CONTACT_PHONE}\n"
                f"- البريد الإلكتروني: {DEFAULT_CONTACT_EMAIL}\n"
                "- الموقع الرسمي: https://tapupayla.com"
            )
        return (
            "Tabii, size yardımcı olabilmemiz için aşağıdaki iletişim kanallarını kullanabilirsiniz:\n"
            f"- WhatsApp: {DEFAULT_CONTACT_WHATSAPP}\n"
            f"- Telefon: {DEFAULT_CONTACT_PHONE}\n"
            f"- E-posta: {DEFAULT_CONTACT_EMAIL}\n"
            "- Çalışma Saatleri: 08.00 – 22.00\n"
            "- Ofis Adresi: CoBAC WorkSpace, Rüstem Paşa, Ragıp Gümüşpala Cd. No:29, 34116 Fatih/İstanbul\n"
            "- Resmi Web Sitesi: https://tapupayla.com"
        )

    def _answer_looks_like_no_info(self, answer: str) -> bool:
        low = (answer or "").lower()
        return any(marker in low for marker in NO_INFO_MARKERS)

    async def _check_qa_match(
        self,
        query: str,
        site_id: str,
    ) -> Optional[Tuple[Dict, float]]:
        """
        Check if there's a matching Q&A pair for the query.
        1. Exact / folded alias match across MongoDB qa_pairs + DEFAULT_QA_PAIRS
        2. Token-overlap boost for short typos (e.g. "tapupayle nedir")
        3. Cosine similarity fallback over question + aliases
        """
        if not query or not query.strip():
            return None

        tr_fold = str.maketrans("çğıİöşüÇĞÖŞÜ", "cgiiosucgosu")

        def _normalize_compact(text: str) -> str:
            folded = (text or "").lower().translate(tr_fold)
            cleaned = re.sub(r"[^\w\s\u0600-\u06FF]", " ", folded, flags=re.UNICODE)
            return re.sub(r"\s+", " ", cleaned).strip()

        qa_pairs: List[Dict] = []
        if site_id:
            mongodb = await get_mongodb()
            if site_id not in self._qa_cache:
                fetched = await mongodb.get_qa_for_rag(site_id)
                self._qa_cache[site_id] = fetched or []
                self._qa_embeddings_cache.pop(site_id, None)
            qa_pairs = self._qa_cache.get(site_id, [])

        # 1. Shared fast matcher (checks MongoDB qa_pairs first, then DEFAULT_QA_PAIRS)
        direct_hit = match_qa_pair(query, site_id=site_id, extra_qa_pairs=qa_pairs)
        if direct_hit:
            logger.info(f"Q&A direct/default match: '{direct_hit.get('question', '')[:50]}'")
            return direct_hit, 1.0

        if not qa_pairs or not site_id:
            return None

        norm_query = _normalize_compact(query)
        query_tokens = set(norm_query.split())

        # 2. Token-overlap boost for short typos
        best_overlap_qa = None
        best_overlap_score = 0.0
        if len(query_tokens) >= 2:
            for qa in qa_pairs:
                candidates = [qa.get("question", "")] + list(qa.get("aliases") or [])
                for cand in candidates:
                    if not isinstance(cand, str) or not cand.strip():
                        continue
                    cand_tokens = set(_normalize_compact(cand).split())
                    if not cand_tokens:
                        continue
                    overlap = len(query_tokens & cand_tokens) / max(len(query_tokens), len(cand_tokens))
                    if overlap > best_overlap_score:
                        best_overlap_score = overlap
                        best_overlap_qa = qa

            if best_overlap_qa and best_overlap_score >= 0.8:
                logger.info(
                    f"Q&A token match: '{best_overlap_qa.get('question', '')[:50]}...' (score={best_overlap_score:.3f})"
                )
                return best_overlap_qa, best_overlap_score

        # 3. Cosine similarity fallback over question + aliases
        try:
            embeddings_model = getattr(self.vector_store, "embeddings", None)
            if embeddings_model is None:
                return None

            qa_by_key: Dict[str, Dict] = {}
            for idx, qa in enumerate(qa_pairs):
                key = str(qa.get("id") or qa.get("_id") or f"qa_{idx}")
                qa_by_key[key] = qa

            if site_id not in self._qa_embeddings_cache:
                qa_embeddings: List[Tuple[str, List[float]]] = []
                for key, qa in qa_by_key.items():
                    candidates = [qa.get("question", "")]
                    aliases = qa.get("aliases") or []
                    if isinstance(aliases, list):
                        candidates.extend(aliases)

                    for cand in candidates:
                        if not isinstance(cand, str) or not cand.strip():
                            continue
                        emb = embeddings_model.embed_query(cand)
                        qa_embeddings.append((key, emb))

                self._qa_embeddings_cache[site_id] = qa_embeddings

            qa_embeddings = self._qa_embeddings_cache.get(site_id, [])
            if not qa_embeddings:
                return None

            query_emb = np.asarray(embeddings_model.embed_query(query), dtype=np.float32)
            query_norm = np.linalg.norm(query_emb)
            if query_norm == 0:
                return None

            best_match = None
            best_score = 0.0

            for key, qa_emb in qa_embeddings:
                emb_arr = np.asarray(qa_emb, dtype=np.float32)
                denom = query_norm * np.linalg.norm(emb_arr)
                if denom <= 0:
                    continue
                similarity = float(np.dot(query_emb, emb_arr) / denom)
                if similarity > best_score:
                    best_score = similarity
                    best_match = qa_by_key.get(key)

            if best_match and best_score >= self.QA_MATCH_THRESHOLD:
                logger.info(
                    f"Q&A embedding match: '{best_match.get('question', '')[:50]}...' (score={best_score:.3f})"
                )
                return best_match, best_score

            return None

        except Exception as e:
            logger.warning(f"Q&A matching error: {e}")
            return None

    def invalidate_qa_cache(self, site_id: str = None):
        """Invalidate Q&A cache for a site or all sites."""
        if site_id:
            self._qa_cache.pop(site_id, None)
            self._qa_embeddings_cache.pop(site_id, None)
        else:
            self._qa_cache.clear()
            self._qa_embeddings_cache.clear()

    async def chat(
        self,
        message: str,
        session_id: str,
        user_id: str = None,
        site_id: str = None,
        stream: bool = False,
    ) -> ChatResponse:
        mongodb = await get_mongodb()

        site_url_filter = None
        site_name = None
        if site_id:
            site = await mongodb.db.sites.find_one({"site_id": site_id})
            if site:
                site_url_filter = site.get("url", "").rstrip("/")
                site_name = site.get("name") or site_url_filter.replace("https://", "").replace("http://", "")
                logger.info(f"Filtering by site_id={site_id}, url={site_url_filter}")

        try:
            rewritten_query = message
            prefetch = getattr(settings, "CHAT_SPECULATIVE_PREFETCH", True)

            if prefetch:
                history, qa_match, retrieved_docs = await asyncio.gather(
                    mongodb.get_conversation_history(session_id),
                    self._check_qa_match(rewritten_query, site_id),
                    self._retrieve_documents(
                        rewritten_query,
                        site_url_filter=site_url_filter,
                        site_id=site_id,
                    ),
                )
            else:
                history, qa_match = await asyncio.gather(
                    mongodb.get_conversation_history(session_id),
                    self._check_qa_match(rewritten_query, site_id),
                )
                retrieved_docs = None

            # Handle short affirmations ("evet", "yes", "tamam") after support offers
            if self._is_contact_affirmation(message, history):
                answer = self._format_contact_response(message)
                sources = [
                    SourceDocument(
                        url="https://tapupayla.com/iletisim/",
                        title="İletişim",
                        content_preview=f"Telefon: {DEFAULT_CONTACT_PHONE} | E-posta: {DEFAULT_CONTACT_EMAIL}",
                        relevance_score=1.0,
                    )
                ]
                await mongodb.save_message(session_id=session_id, role="user", content=message, site_id=site_id)
                await mongodb.save_message(
                    session_id=session_id,
                    role="assistant",
                    content=answer,
                    sources=[s.dict() for s in sources],
                    site_id=site_id,
                )
                return ChatResponse(
                    answer=answer,
                    sources=sources,
                    confidence=0.98,
                    follow_up_questions=[],
                    session_id=session_id,
                )

            if qa_match:
                qa_pair, qa_score = qa_match
                logger.info(f"Using Q&A pair response (score: {qa_score:.3f})")

                answer = qa_pair["answer"]
                qa_id = str(qa_pair.get("id") or qa_pair.get("_id") or "default")
                sources = [SourceDocument(
                    url=f"qa://{qa_id}",
                    title="Trained Q&A Response",
                    content_preview=qa_pair["question"][:200],
                    relevance_score=qa_score,
                )]
                confidence = min(0.98, qa_score + 0.05)

                # Only increment count for real MongoDB QA docs
                if qa_pair.get("_id") or (qa_pair.get("id") and not str(qa_pair["id"]).startswith("qa-tapupayla-overview-")):
                    try:
                        await mongodb.increment_qa_use_count(qa_id)
                    except Exception as e:
                        logger.debug(f"Could not increment QA count for {qa_id}: {e}")

                await mongodb.save_message(session_id=session_id, role="user", content=message, site_id=site_id)
                await mongodb.save_message(
                    session_id=session_id,
                    role="assistant",
                    content=answer,
                    sources=[s.dict() for s in sources],
                    site_id=site_id,
                )

                return ChatResponse(
                    answer=answer,
                    sources=sources,
                    confidence=confidence,
                    follow_up_questions=[],
                    session_id=session_id,
                )

            # No Q&A match - use prefetched retrieval or fetch now
            if retrieved_docs is None:
                retrieved_docs = await self._retrieve_documents(
                    rewritten_query,
                    site_url_filter=site_url_filter,
                    site_id=site_id,
                )

            relevant_docs = await self._grade_documents(rewritten_query, retrieved_docs)
            context, sources = self._build_context(relevant_docs)

            answer = await self._generate_response(
                question=message,
                context=context,
                history=history,
                user_id=user_id,
                site_name=site_name,
            )

            # Fallback to live tapupayla.com search if documents didn't answer a TapuPayla query
            if self._answer_looks_like_no_info(answer) or not relevant_docs:
                if is_tapupayla_query(message):
                    logger.info("Docs lacked answer for TapuPayla query; checking tapupayla.com fallback...")
                    web_docs = await asyncio.to_thread(
                        self.vector_store.search_tapupayla_website_fallback,
                        message,
                    )
                    if web_docs:
                        web_pairs = [(doc, 0.5) for doc in web_docs]
                        web_context, web_sources = self._build_context(web_pairs)
                        web_answer = await self._generate_response(
                            question=message,
                            context=web_context,
                            history=history,
                            user_id=user_id,
                            site_name=site_name,
                        )
                        if not self._answer_looks_like_no_info(web_answer):
                            answer = web_answer
                            sources = web_sources
                            relevant_docs = web_pairs
                        else:
                            answer = format_no_info_with_contact(message)
                    else:
                        answer = format_no_info_with_contact(message)

            confidence = self._calculate_confidence(relevant_docs)

            await mongodb.save_message(session_id=session_id, role="user", content=message, site_id=site_id)
            await mongodb.save_message(
                session_id=session_id,
                role="assistant",
                content=answer,
                sources=[s.dict() for s in sources],
                site_id=site_id,
            )

            return ChatResponse(
                answer=answer,
                sources=sources,
                confidence=confidence,
                follow_up_questions=[],
                session_id=session_id,
            )

        except Exception as e:
            logger.error(f"RAG engine error: {e}")
            raise

    async def chat_stream(
        self,
        message: str,
        session_id: str,
        user_id: str = None,
        site_id: str = None,
    ) -> AsyncGenerator[str, None]:
        """Stream a chat response (history + retrieval run in parallel)."""
        mongodb = await get_mongodb()

        site_url_filter = None
        site_name = None
        if site_id:
            site = await mongodb.db.sites.find_one({"site_id": site_id})
            if site:
                site_url_filter = site.get("url", "").rstrip("/")
                site_name = site.get("name") or site_url_filter.replace("https://", "").replace("http://", "")

        try:
            rewritten_query = message
            history, retrieved_docs = await asyncio.gather(
                mongodb.get_conversation_history(session_id),
                self._retrieve_documents(
                    rewritten_query,
                    site_url_filter=site_url_filter,
                    site_id=site_id,
                ),
            )
            relevant_docs = await self._grade_documents(rewritten_query, retrieved_docs)
            context, sources = self._build_context(relevant_docs)

            prompt = self._build_prompt(message, context, history)
            system_prompt = self._get_system_prompt(site_name)

            full_response = ""
            async for chunk in self.ollama.generate_stream(
                prompt,
                system_prompt,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS,
            ):
                full_response += chunk
                yield chunk

            await mongodb.save_message(session_id, "user", message, site_id=site_id)
            await mongodb.save_message(
                session_id,
                "assistant",
                full_response,
                sources=[s.dict() for s in sources],
                site_id=site_id,
            )

        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"\n\nError: {str(e)}"

    async def _rewrite_query(
        self,
        query: str,
        history: List[Dict],
    ) -> str:
        """Rewrite query with conversation context."""
        if not history:
            return query

        history_text = "\n".join([
            f"{m['role'].title()}: {m['content'][:200]}"
            for m in history[-4:]
        ])

        prompt = f"""Given the conversation history and the user's new question, rewrite the question to be a standalone search query that captures the full context.

Conversation history:
{history_text}

New question: {query}

Rewritten search query (just the query, no explanation):"""

        try:
            rewritten = await self.ollama.generate(
                prompt,
                temperature=0.3,
                max_tokens=150,
            )
            return rewritten.strip() or query
        except Exception as e:
            logger.warning(f"Query rewriting failed: {e}")
            return query

    async def _retrieve_documents(
        self,
        query: str,
        k: int = None,
        site_url_filter: str = None,
        site_id: str = None,
    ) -> List[Tuple[Document, float]]:
        """Retrieve relevant documents scoped by site_id first, then site_url."""
        k_val = k or settings.RETRIEVAL_K
        oversample = max(1, getattr(settings, "RAG_RETRIEVAL_OVERSAMPLE", 4))
        vs = self.vector_store
        sf = site_url_filter
        sid = site_id

        def _sync_retrieve() -> List[Tuple[Document, float]]:
            results = vs.similarity_search_with_score(query, k=k_val * oversample)
            if sid or sf:
                filtered_results = []
                for doc, score in results:
                    meta = doc.metadata or {}
                    doc_site_id = meta.get("site_id")
                    doc_url = meta.get("url", "") or meta.get("source", "")
                    if sid and doc_site_id == sid:
                        filtered_results.append((doc, score))
                    elif not doc_site_id and sid and doc_url.startswith(f"doc://{sid}/"):
                        filtered_results.append((doc, score))
                    elif not doc_site_id and sf and doc_url.startswith(sf):
                        filtered_results.append((doc, score))
                results = filtered_results
                logger.info(
                    f"Filtered to {len(results)} docs for site_id={sid} / url={sf}"
                )
            results.sort(key=lambda x: x[1])
            return results[:k_val]

        return await asyncio.to_thread(_sync_retrieve)

    async def _grade_documents(
        self,
        query: str,
        docs: List[Tuple[Document, float]],
    ) -> List[Tuple[Document, float]]:
        """Grade documents for relevance."""
        if not docs:
            return []

        graded = []
        for doc, score in docs:
            if score < 1.5:
                graded.append((doc, score))
            else:
                query_terms = set(query.lower().split())
                doc_text = doc.page_content.lower()
                overlap = sum(1 for term in query_terms if term in doc_text)
                if overlap >= len(query_terms) * 0.3:
                    graded.append((doc, score))
        return graded

    def _build_context(
        self,
        docs: List[Tuple[Document, float]],
    ) -> Tuple[str, List[SourceDocument]]:
        """Build context string and source list from documents."""
        if not docs:
            return "", []

        context_parts = []
        sources = []
        seen_urls = set()

        chunk_limit = getattr(settings, "RAG_CONTEXT_CHUNK_MAX_CHARS", 900)
        for doc, score in docs:
            body = _truncate_text(doc.page_content, chunk_limit)
            context_parts.append(f"\n{body}")

            url = doc.metadata.get("url", "") or doc.metadata.get("source", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append(SourceDocument(
                    url=url,
                    title=doc.metadata.get("title", "TapuPayla"),
                    content_preview=doc.page_content[:200] + "...",
                    relevance_score=max(0, min(1, 1 - score / 2)),
                ))

        context = "\n\n---\n\n".join(context_parts)
        return context, sources

    def _get_system_prompt(self, site_name: str = None) -> str:
        site_desc = site_name if site_name else "this website"
        return (
            f"You are the official assistant for {site_desc}. "
            "Answer using the facts in [Reference Information]. "
            "If the user asks a general question like 'what is this' or 'tell me about it', "
            "synthesize a helpful overview from whatever relevant details are present in [Reference Information]. "
            "Only say you don't have the information if [Reference Information] is empty or completely unrelated. "
            "Do NOT invent facts or use outside dictionary definitions. "
            "Always reply in the same language as the user's question."
        )

    def _build_prompt(
        self,
        question: str,
        context: str,
        history: List[Dict],
    ) -> str:
        """Build the full prompt with context and history."""
        history_text = ""
        if history:
            hmax = getattr(settings, "CHAT_HISTORY_MAX_MESSAGES", 4)
            cmax = getattr(settings, "CHAT_HISTORY_MESSAGE_MAX_CHARS", 350)
            history_text = "\n".join([
                f"{m['role'].title()}: {_truncate_text(m.get('content', '') or '', cmax)}"
                for m in history[-hmax:]
            ])
            history_text = f"Previous conversation:\n{history_text}\n\n"

        reference_block = (
            context
            if context and context.strip()
            else "NO_RELEVANT_DOCUMENTS_FOUND"
        )

        return (
            f"{history_text}[Reference Information]\n"
            f"{reference_block}\n\n"
            f"[User's Question]\n"
            f"{question}\n\n"
            "[Instructions]\n"
            "Answer strictly from [Reference Information]. If [Reference Information] is "
            "NO_RELEVANT_DOCUMENTS_FOUND or does not contain the answer, state clearly that you do not "
            "have that information in the site's documents and do not invent or use generic dictionary "
            "definitions. Reply in the user's language, keeping it concise."
        )

    async def _generate_response(
        self,
        question: str,
        context: str,
        history: List[Dict],
        user_id: str = None,
        site_name: str = None,
    ) -> str:
        """Generate the response using the LLM."""
        prompt = self._build_prompt(question, context, history)
        system_prompt = self._get_system_prompt(site_name)

        if user_id:
            mongodb = await get_mongodb()
            user_memory = await mongodb.get_user_memory(user_id)
            if user_memory:
                system_prompt += f"\n\nUser preferences: {user_memory}"

        response = await self.ollama.generate(
            prompt,
            system_prompt,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
        )
        return response.strip()

    async def _generate_follow_ups(
        self,
        question: str,
        answer: str,
    ) -> List[str]:
        """Generate follow-up question suggestions."""
        prompt = f"""Based on this Q&A, suggest 2-3 natural follow-up questions the user might ask.

Question: {question}
Answer: {answer[:500]}

Return only the questions, one per line, no numbering:"""

        try:
            response = await self.ollama.generate(
                prompt,
                temperature=0.7,
                max_tokens=200,
            )

            lines = response.strip().split("\n")
            questions = [
                line.strip().strip("-").strip("•").strip()
                for line in lines
                if line.strip() and "?" in line
            ][:3]

            return questions
        except Exception as e:
            logger.warning(f"Follow-up generation failed: {e}")
            return []

    def _calculate_confidence(
        self,
        docs: List[Tuple[Document, float]],
    ) -> float:
        """Calculate confidence score based on document relevance."""
        if not docs:
            return 0.3

        scores = [max(0, min(1, 1 - score / 2)) for _, score in docs]
        avg_score = sum(scores) / len(scores)
        source_bonus = min(0.2, len(docs) * 0.05)

        return min(0.95, avg_score + source_bonus)


# Singleton instance
_rag_engine: Optional[RAGEngine] = None


def get_rag_engine() -> RAGEngine:
    """Get or create RAGEngine instance."""
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGEngine()
    return _rag_engine
