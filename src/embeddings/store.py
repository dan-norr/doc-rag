"""
store.py - Persistência de chunks e embeddings no PostgreSQL + pgvector.

Multi-tenant: todas as queries filtram por company_id.
Upsert por (company_id, chunk_hash) evita duplicatas em reprocessamento.
"""

import hashlib
import logging
import secrets
import uuid
from contextlib import contextmanager
from typing import Any, Generator, Optional

import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector

from ..ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class VectorStore:
    """Interface de escrita e leitura para documentos + embeddings no pgvector."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._conn: Optional[psycopg2.extensions.connection] = None

    def connect(self) -> None:
        self._conn = psycopg2.connect(self.dsn)
        register_vector(self._conn)
        logger.info("Conectado ao PostgreSQL + pgvector")

    def disconnect(self) -> None:
        if self._conn and not self._conn.closed:
            self._conn.close()

    @contextmanager
    def _cursor(self) -> Generator[psycopg2.extensions.cursor, None, None]:
        if not self._conn or self._conn.closed:
            self.connect()
        with self._conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            yield cur
        self._conn.commit()

    # ── Company management ────────────────────────────────────────────────────

    def create_company(self, name: str, slug: str) -> dict[str, Any]:
        """Cria uma nova empresa (tenant)."""
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO companies (name, slug) VALUES (%s, %s) RETURNING id, name, slug, created_at",
                (name, slug),
            )
            return dict(cur.fetchone())

    def get_company_by_slug(self, slug: str) -> Optional[dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute("SELECT id, name, slug, created_at FROM companies WHERE slug = %s", (slug,))
            row = cur.fetchone()
            return dict(row) if row else None

    def list_companies(self) -> list[dict[str, Any]]:
        with self._cursor() as cur:
            cur.execute("SELECT id, name, slug, created_at FROM companies ORDER BY created_at DESC")
            return [dict(r) for r in cur.fetchall()]

    # ── API Key management ────────────────────────────────────────────────────

    def create_api_key(self, company_id: str, label: str = "default") -> dict[str, Any]:
        """
        Gera uma nova API key para uma empresa.

        Retorna a key em texto apenas nesta chamada - o banco armazena apenas o hash.
        """
        raw_key = f"dr_{secrets.token_urlsafe(32)}"
        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO api_keys (company_id, key_hash, label) VALUES (%s, %s, %s) RETURNING id, label, created_at",
                (company_id, key_hash, label),
            )
            row = dict(cur.fetchone())

        return {**row, "api_key": raw_key}  # key retornada só aqui

    def resolve_api_key(self, raw_key: str) -> Optional[str]:
        """
        Resolve uma API key para company_id.

        Args:
            raw_key: Key em texto enviada no header X-API-Key.

        Returns:
            company_id (UUID string) ou None se inválida/revogada.
        """
        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
        with self._cursor() as cur:
            cur.execute(
                """
                SELECT ak.company_id FROM api_keys ak
                WHERE ak.key_hash = %s AND ak.revoked_at IS NULL
                """,
                (key_hash,),
            )
            row = cur.fetchone()
            return str(row["company_id"]) if row else None

    # ── Document operations ───────────────────────────────────────────────────

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        company_id: str,
    ) -> int:
        """
        Insere chunks com embeddings para um tenant. Ignora duplicatas por hash.

        Args:
            chunks: Chunks a indexar.
            embeddings: Vetores na mesma ordem dos chunks.
            company_id: UUID da empresa dona dos documentos.

        Returns:
            Número de novos registros inseridos.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks e embeddings devem ter o mesmo comprimento")

        rows = [
            (
                str(uuid.uuid4()),
                company_id,
                chunk.source,
                chunk.title,
                chunk.text,
                chunk.chunk_index,
                chunk.hash,
                psycopg2.extras.Json(chunk.metadata),
                embedding,
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]

        sql = """
            INSERT INTO documents
                (id, company_id, source, title, chunk_text, chunk_index, chunk_hash, metadata, embedding)
            VALUES %s
            ON CONFLICT (company_id, chunk_hash) DO NOTHING
        """

        with self._cursor() as cur:
            psycopg2.extras.execute_values(cur, sql, rows, page_size=100)
            inserted = cur.rowcount

        logger.info(f"Upsert: {inserted}/{len(rows)} novos chunks (company: {company_id})")
        return inserted

    def similarity_search(
        self,
        query_embedding: list[float],
        company_id: str,
        top_k: int = 5,
        similarity_threshold: float = 0.0,
    ) -> list[dict[str, Any]]:
        """
        Busca chunks similares filtrados por tenant.

        Args:
            query_embedding: Vetor da query.
            company_id: Filtra apenas documentos desta empresa.
            top_k: Máximo de resultados.
            similarity_threshold: Score mínimo (0 a 1).

        Returns:
            Lista de chunks com similarity_score, ordenada por relevância.
        """
        sql = """
            SELECT
                id, source, title, chunk_text, chunk_index, metadata,
                1 - (embedding <=> %s::vector) AS similarity_score
            FROM documents
            WHERE company_id = %s
              AND 1 - (embedding <=> %s::vector) >= %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        with self._cursor() as cur:
            cur.execute(sql, (query_embedding, company_id, query_embedding, similarity_threshold, query_embedding, top_k))
            return [dict(r) for r in cur.fetchall()]

    def list_documents(self, company_id: str) -> list[dict[str, Any]]:
        """Lista documentos indexados de um tenant com contagem de chunks."""
        sql = """
            SELECT source, COUNT(*) AS chunk_count, MIN(created_at) AS indexed_at
            FROM documents
            WHERE company_id = %s
            GROUP BY source
            ORDER BY indexed_at DESC
        """
        with self._cursor() as cur:
            cur.execute(sql, (company_id,))
            return [dict(r) for r in cur.fetchall()]

    def delete_document(self, source: str, company_id: str) -> int:
        """Remove todos os chunks de um documento de um tenant."""
        with self._cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE source = %s AND company_id = %s",
                (source, company_id),
            )
            deleted = cur.rowcount
        logger.info(f"Removidos {deleted} chunks de '{source}' (company: {company_id})")
        return deleted

    def health_check(self) -> bool:
        try:
            with self._cursor() as cur:
                cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                return cur.fetchone() is not None
        except Exception as e:
            logger.error(f"Health check falhou: {e}")
            return False
