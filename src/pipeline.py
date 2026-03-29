"""
pipeline.py - Orquestração do pipeline RAG multi-tenant.

Ingestão: carrega → limpa → chunka → embedda → indexa (por empresa)
Consulta:  embeda query → recupera (filtrado por empresa) → reranqueia → gera resposta
"""

import logging
import os
from pathlib import Path
from typing import Optional

import yaml

from .ingestion.loader import load_directory, load_file
from .ingestion.cleaner import clean
from .ingestion.chunker import chunk_document
from .embeddings.generator import EmbeddingGenerator
from .embeddings.store import VectorStore
from .retrieval.retriever import Retriever
from .retrieval.reranker import Reranker
from .generation.generator import GenerationResult, ResponseGenerator

logger = logging.getLogger(__name__)


def load_config(config_path: Path = Path("config.yaml")) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if dsn := os.getenv("DATABASE_URL"):
        cfg["database"]["dsn"] = dsn
    return cfg


def build_dsn(cfg: dict) -> str:
    if dsn := cfg["database"].get("dsn"):
        return dsn
    db = cfg["database"]
    return f"postgresql://{db['user']}:{db['password']}@{db['host']}:{db['port']}/{db['name']}"


class DocRAGPipeline:
    """Pipeline RAG multi-tenant para documentos internos de empresa."""

    def __init__(self, config_path: Path = Path("config.yaml")) -> None:
        self.cfg = load_config(config_path)
        dsn = build_dsn(self.cfg)

        emb_cfg = self.cfg["openai"]
        ret_cfg = self.cfg["retrieval"]

        self.store = VectorStore(dsn=dsn)
        self.store.connect()

        self.generator = EmbeddingGenerator(
            model=emb_cfg["embedding_model"],
            batch_size=emb_cfg["batch_size"],
            max_retries=emb_cfg["max_retries"],
            retry_base_delay=emb_cfg["retry_base_delay"],
        )

        self.retriever = Retriever(
            store=self.store,
            generator=self.generator,
            top_k=ret_cfg["top_k"],
            similarity_threshold=ret_cfg["similarity_threshold"],
        )

        self.reranker = Reranker(
            rerank_top_n=ret_cfg["rerank_top_n"],
        )

        self.response_generator = ResponseGenerator(
            model=emb_cfg["generation_model"],
            temperature=emb_cfg["temperature"],
            max_tokens=emb_cfg["max_tokens"],
        )

    def ingest(self, directory: Path, company_id: str) -> dict:
        """
        Processa e indexa todos os documentos de um diretório para um tenant.

        Args:
            directory: Diretório com os documentos da empresa.
            company_id: UUID da empresa.

        Returns:
            Estatísticas: arquivos processados, chunks gerados/inseridos.
        """
        chunk_cfg = self.cfg["chunking"]
        total_chunks = 0
        total_inserted = 0
        files_processed = 0

        for file_path, raw_text in load_directory(directory):
            logger.info(f"Processando {file_path.name}...")
            cleaned_text = clean(raw_text)
            source = file_path.stem.replace("_", " ").replace("-", " ").title()

            # Escolhe estratégia automaticamente pelo tipo de arquivo
            strategy = chunk_cfg["strategy"]
            if file_path.suffix.lower() in {".md", ".docx"}:
                strategy = "heading"

            chunks = chunk_document(
                text=cleaned_text,
                source=source,
                strategy=strategy,
                chunk_size=chunk_cfg["chunk_size"],
                overlap=chunk_cfg["overlap"],
                min_chunk_size=chunk_cfg["min_chunk_size"],
            )

            if not chunks:
                logger.warning(f"{file_path.name}: nenhum chunk gerado")
                continue

            embeddings = self.generator.generate(chunks)
            inserted = self.store.upsert_chunks(chunks, embeddings, company_id)

            total_chunks += len(chunks)
            total_inserted += inserted
            files_processed += 1

        stats = {
            "files_processed": files_processed,
            "chunks_generated": total_chunks,
            "chunks_inserted": total_inserted,
        }
        logger.info(f"Ingestão concluída: {stats}")
        return stats

    def ingest_file(self, file_path: Path, company_id: str) -> dict:
        """Indexa um único arquivo para um tenant."""
        chunk_cfg = self.cfg["chunking"]
        raw_text = load_file(file_path)
        cleaned_text = clean(raw_text)
        source = file_path.stem.replace("_", " ").replace("-", " ").title()

        strategy = "heading" if file_path.suffix.lower() in {".md", ".docx"} else chunk_cfg["strategy"]

        chunks = chunk_document(
            text=cleaned_text,
            source=source,
            strategy=strategy,
            chunk_size=chunk_cfg["chunk_size"],
            overlap=chunk_cfg["overlap"],
            min_chunk_size=chunk_cfg["min_chunk_size"],
        )

        embeddings = self.generator.generate(chunks)
        inserted = self.store.upsert_chunks(chunks, embeddings, company_id)

        return {"source": source, "chunks_generated": len(chunks), "chunks_inserted": inserted}

    def query(self, question: str, company_id: str) -> GenerationResult:
        """
        Executa consulta RAG filtrada por tenant.

        Args:
            question: Pergunta do usuário.
            company_id: Filtra documentos desta empresa.

        Returns:
            GenerationResult com resposta, fontes e métricas.
        """
        chunks = self.retriever.retrieve(question, company_id=company_id)
        reranked = self.reranker.rerank(question, chunks)
        return self.response_generator.generate(question, reranked)
