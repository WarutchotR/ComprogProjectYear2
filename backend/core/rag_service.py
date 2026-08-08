import os
import pickle
import logging
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from langchain.schema import Document
from typing import List, Dict, Any, Tuple
import asyncio

from .llm_client import LLMClient

logger = logging.getLogger("rag.service")

_rag_service_instance = None


def tokenize_text(text: str) -> List[str]:
    """Tokenize Thai and English text for BM25 keyword search."""
    if not text:
        return []
    raw_tokens = re.findall(r'[\u0E00-\u0E7F]+|[a-zA-Z0-9]+', text.lower())
    tokens = []
    for t in raw_tokens:
        tokens.append(t)
        if re.match(r'^[\u0E00-\u0E7F]+$', t) and len(t) > 3:
            for i in range(len(t) - 2):
                tokens.append(t[i:i+3])
    return tokens


class RAGService:
    def __init__(self):
        logger.info("Initializing RAG Models (e5-large & MiniLM-reranker)...")
        self.embedder = SentenceTransformer("intfloat/multilingual-e5-large")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.llm_client = LLMClient()
        self.indices = {}
        self.storage_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "indices")
        os.makedirs(self.storage_dir, exist_ok=True)
        self._load_persisted_indices()

    @classmethod
    def get_instance(cls):
        global _rag_service_instance
        if _rag_service_instance is None:
            _rag_service_instance = cls()
        return _rag_service_instance

    def _load_persisted_indices(self):
        """Load any previously saved indices from storage_dir."""
        try:
            for filename in os.listdir(self.storage_dir):
                if filename.endswith(".pkl"):
                    filepath = os.path.join(self.storage_dir, filename)
                    doc_key = filename[:-4]
                    with open(filepath, "rb") as f:
                        data = pickle.load(f)
                        faiss_bytes = data["faiss_bytes"]
                        faiss_index = faiss.deserialize_index(faiss_bytes)
                        bm25_index = data["bm25_index"]
                        documents = data["documents"]
                        self.indices[doc_key] = (faiss_index, bm25_index, documents)
                    logger.info(f"Loaded persisted index for {doc_key}")
        except Exception as e:
            logger.warning(f"Failed to load persisted indices: {e}")

    def _persist_index(self, filename: str):
        """Save FAISS and BM25 index to disk for persistence."""
        try:
            if filename not in self.indices:
                return
            faiss_index, bm25_index, documents = self.indices[filename]
            faiss_bytes = faiss.serialize_index(faiss_index)
            save_path = os.path.join(self.storage_dir, f"{filename}.pkl")
            with open(save_path, "wb") as f:
                pickle.dump({
                    "faiss_bytes": faiss_bytes,
                    "bm25_index": bm25_index,
                    "documents": documents
                }, f)
            logger.info(f"Persisted index for {filename} to {save_path}")
        except Exception as e:
            logger.error(f"Error persisting index for {filename}: {e}")

    async def create_index(self, documents: List[Document], filename: str, progress_callback=None):
        try:
            if progress_callback:
                await progress_callback(20, "กำลังเตรียมข้อมูลเอกสาร...")

            texts = [doc.page_content for doc in documents]

            if progress_callback:
                await progress_callback(40, "กำลังสร้าง Vector Embeddings...")

            embeddings = self.embedder.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
                batch_size=32,
                convert_to_numpy=True
            )

            if progress_callback:
                await progress_callback(70, "กำลังสร้าง FAISS Index...")

            faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
            faiss_index.add(np.array(embeddings, dtype=np.float32))

            if progress_callback:
                await progress_callback(85, "กำลังสร้าง BM25 Index...")

            tokenized_corpus = [tokenize_text(text) for text in texts]
            bm25_index = BM25Okapi(tokenized_corpus)

            if progress_callback:
                await progress_callback(95, "กำลังบันทึก Index...")

            self.indices[filename] = (faiss_index, bm25_index, documents)
            self._persist_index(filename)

            if progress_callback:
                await progress_callback(100, "เสร็จสิ้น!")

            return True
        except Exception as e:
            logger.error(f"Error creating index: {e}")
            return False

    def hybrid_search(self, query: str, filename: str, top_k: int = 10, use_reranker: bool = True) -> List[Document]:
        if filename not in self.indices:
            return []

        faiss_index, bm25_index, documents = self.indices[filename]

        query_embedding = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        semantic_scores, semantic_indices = faiss_index.search(
            np.array(query_embedding, dtype=np.float32), top_k * 2
        )

        query_tokens = tokenize_text(query)
        bm25_scores = bm25_index.get_scores(query_tokens)

        semantic_scores = semantic_scores[0]
        semantic_indices = semantic_indices[0]

        if len(bm25_scores) > 0:
            max_bm25 = max(bm25_scores)
            if max_bm25 > 0:
                bm25_scores = bm25_scores / max_bm25

        combined_results = []
        for i, doc_idx in enumerate(semantic_indices):
            if doc_idx < len(documents):
                combined_score = 0.7 * semantic_scores[i] + 0.3 * bm25_scores[doc_idx]
                combined_results.append((combined_score, doc_idx))

        combined_results.sort(reverse=True, key=lambda x: x[0])

        if use_reranker and len(combined_results) > 0:
            candidate_indices = [idx for _, idx in combined_results[:min(top_k * 2, len(combined_results))]]

            rerank_pairs = []
            for doc_idx in candidate_indices:
                doc_text = documents[doc_idx].page_content
                rerank_pairs.append((query, doc_text))

            rerank_scores = self.reranker.predict(rerank_pairs)
            reranked_results = [(score, candidate_indices[i]) for i, score in enumerate(rerank_scores)]
            reranked_results.sort(reverse=True, key=lambda x: x[0])
            final_results = reranked_results[:top_k]
        else:
            final_results = combined_results[:top_k]

        result_docs = []
        for score, doc_idx in final_results:
            doc = documents[doc_idx]
            doc.metadata['relevance_score'] = float(score)
            result_docs.append(doc)

        return result_docs
    
    async def query(self, question: str, filename: str) -> Dict[str, Any]:
        try:
            relevant_docs = self.hybrid_search(question, filename, top_k=5)
            
            if not relevant_docs:
                return {
                    "answer": "ขออภัยครับ ไม่พบข้อมูลที่เกี่ยวข้องในเอกสาร",
                    "sources": []
                }
            
            answer = await self.llm_client.generate_answer(question, relevant_docs)
            
            sources = []
            for doc in relevant_docs:
                sources.append({
                    "source": doc.metadata.get("source", filename),
                    "page": doc.metadata.get("page", 1),
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "relevance_score": doc.metadata.get("relevance_score", 0.0)
                })
            
            return {
                "answer": answer,
                "sources": sources
            }
            
        except Exception as e:
            print(f"Error in query: {e}")
            return {
                "answer": f"เกิดข้อผิดพลาด: {str(e)}",
                "sources": []
            }

