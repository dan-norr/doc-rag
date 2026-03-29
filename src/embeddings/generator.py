"""
generator.py - Geração de embeddings via OpenAI text-embedding-3-small.

Processa chunks em batch com retry automático (exponential backoff)
e cache local para evitar reprocessamento desnecessário.
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

from openai import OpenAI, RateLimitError, APIError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from ..ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

_CACHE_FILE = Path(".embedding_cache.json")


class EmbeddingGenerator:
    """
    Gera e cacheia embeddings para chunks de texto jurídico.

    Usa text-embedding-3-small (1536 dims) - melhor custo-benefício
    para domínio especializado sem necessidade das 3072 dims do large.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        batch_size: int = 100,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        cache_path: Optional[Path] = None,
    ) -> None:
        """
        Args:
            model: Modelo de embedding OpenAI.
            batch_size: Número máximo de textos por chamada de API.
            max_retries: Tentativas em caso de rate limit.
            retry_base_delay: Delay base em segundos para backoff.
            cache_path: Caminho para o arquivo JSON de cache local.
        """
        self.client = OpenAI()
        self.model = model
        self.batch_size = batch_size
        self._cache_path = cache_path or _CACHE_FILE
        self._cache: dict[str, list[float]] = self._load_cache()

        # Configura retry com tenacity
        self._embed_with_retry = retry(
            retry=retry_if_exception_type((RateLimitError, APIError)),
            stop=stop_after_attempt(max_retries),
            wait=wait_exponential(multiplier=retry_base_delay, min=1, max=60),
            before_sleep=before_sleep_log(logger, logging.WARNING),
        )(self._call_api)

    def generate(self, chunks: list[Chunk]) -> list[list[float]]:
        """
        Gera embeddings para uma lista de chunks.

        Chunks com hash já presente no cache não fazem chamada de API.
        Novos embeddings são persistidos no cache ao final.

        Args:
            chunks: Lista de chunks para embedar.

        Returns:
            Lista de vetores (1536 floats cada) na mesma ordem dos chunks.
        """
        embeddings: list[Optional[list[float]]] = [None] * len(chunks)
        to_compute: list[tuple[int, Chunk]] = []

        for i, chunk in enumerate(chunks):
            if chunk.hash in self._cache:
                embeddings[i] = self._cache[chunk.hash]
            else:
                to_compute.append((i, chunk))

        cache_hits = len(chunks) - len(to_compute)
        logger.info(f"Embeddings: {cache_hits} do cache, {len(to_compute)} a gerar")

        # Processa em batches
        for batch_start in range(0, len(to_compute), self.batch_size):
            batch = to_compute[batch_start : batch_start + self.batch_size]
            indices = [b[0] for b in batch]
            texts = [b[1].text for b in batch]
            hashes = [b[1].hash for b in batch]

            t0 = time.perf_counter()
            vectors = self._embed_with_retry(texts)
            elapsed = time.perf_counter() - t0

            logger.info(
                f"Batch {batch_start // self.batch_size + 1}: "
                f"{len(texts)} embeddings em {elapsed:.2f}s"
            )

            for idx, vec, h in zip(indices, vectors, hashes):
                embeddings[idx] = vec
                self._cache[h] = vec

        self._save_cache()
        return embeddings  # type: ignore[return-value]

    def embed_query(self, query: str) -> list[float]:
        """
        Gera embedding para uma query de consulta (não usa cache).

        Args:
            query: Texto da pergunta do usuário.

        Returns:
            Vetor de embedding (1536 floats).
        """
        vectors = self._embed_with_retry([query])
        return vectors[0]

    def _call_api(self, texts: list[str]) -> list[list[float]]:
        """Chama a OpenAI Embeddings API e retorna vetores."""
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def _load_cache(self) -> dict[str, list[float]]:
        if self._cache_path.exists():
            try:
                return json.loads(self._cache_path.read_text())
            except Exception:
                logger.warning("Cache de embeddings corrompido, iniciando do zero.")
        return {}

    def _save_cache(self) -> None:
        try:
            self._cache_path.write_text(json.dumps(self._cache))
        except Exception as e:
            logger.warning(f"Não foi possível salvar cache: {e}")
