"""
retriever.py - Busca por similaridade no pgvector, filtrada por tenant.
"""

import logging
import time
from typing import Any

from ..embeddings.generator import EmbeddingGenerator
from ..embeddings.store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        generator: EmbeddingGenerator,
        top_k: int = 5,
        similarity_threshold: float = 0.45,
    ) -> None:
        self.store = store
        self.generator = generator
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(self, query: str, company_id: str) -> list[dict[str, Any]]:
        """
        Recupera os top_k chunks mais relevantes para a query dentro de um tenant.

        Args:
            query: Pergunta do usuário.
            company_id: Filtra documentos desta empresa.

        Returns:
            Lista de chunks ordenados por relevância decrescente.
        """
        t0 = time.perf_counter()
        query_embedding = self.generator.embed_query(query)
        results = self.store.similarity_search(
            query_embedding=query_embedding,
            company_id=company_id,
            top_k=self.top_k,
            similarity_threshold=self.similarity_threshold,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(f"Retrieval: {len(results)} chunks em {elapsed_ms:.0f}ms (company: {company_id})")
        return results
