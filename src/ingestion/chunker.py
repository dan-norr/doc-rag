"""
chunker.py - Chunking de documentos internos preservando estrutura hierárquica.

Estratégia primária: chunking por heading (H1/H2/H3 de .docx e Markdown).
Estratégia secundária: chunking por artigo (documentos jurídicos legados).
Fallback: chunking por tamanho fixo com overlap.

Decisão de design: documentos corporativos (SOPs, políticas, manuais) são
organizados em seções. Manter cada seção como unidade semântica preserva
o contexto - uma instrução de procedimento só faz sentido dentro da sua seção.
"""

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import tiktoken

logger = logging.getLogger(__name__)

# Heading Markdown/docx: # Título, ## Subtítulo, ### Seção
_HEADING_PATTERN = re.compile(r"(?m)^(#{1,4})\s+(.+)$")

# Artigos jurídicos (mantido para compatibilidade)
_ARTICLE_PATTERN = re.compile(
    r"(?m)^(?:Art\.|Artigo)\s+\d+[º°]?\s*(?:[-–.]|\s)",
    re.IGNORECASE,
)

_TOKENIZER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    """Unidade mínima de texto indexável com metadados de proveniência."""

    text: str
    source: str
    chunk_index: int
    title: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

    @property
    def token_count(self) -> int:
        return len(_TOKENIZER.encode(self.text))


def chunk_document(
    text: str,
    source: str,
    strategy: str = "heading",
    chunk_size: int = 1000,
    overlap: int = 100,
    min_chunk_size: int = 50,
) -> list[Chunk]:
    """
    Divide um documento em chunks indexáveis.

    Args:
        text: Texto limpo do documento.
        source: Nome/identificador do documento.
        strategy: "heading" (padrão), "article", "fixed".
        chunk_size: Tamanho máximo em tokens para estratégia "fixed".
        overlap: Tokens de overlap entre chunks fixos.
        min_chunk_size: Chunks menores são descartados.

    Returns:
        Lista de Chunk com texto, metadados e posição no documento.
    """
    if strategy == "heading":
        chunks = _chunk_by_heading(text, source)
        if len(chunks) < 2:
            logger.warning(f"{source}: {len(chunks)} heading(s) detectados. Fallback para tamanho fixo.")
            chunks = _chunk_by_fixed_size(text, source, chunk_size, overlap)
    elif strategy == "article":
        chunks = _chunk_by_article(text, source)
        if len(chunks) < 3:
            logger.warning(f"{source}: {len(chunks)} artigos detectados. Fallback para tamanho fixo.")
            chunks = _chunk_by_fixed_size(text, source, chunk_size, overlap)
    elif strategy == "fixed":
        chunks = _chunk_by_fixed_size(text, source, chunk_size, overlap)
    else:
        raise ValueError(f"Estratégia desconhecida: {strategy}. Use 'heading', 'article' ou 'fixed'.")

    before = len(chunks)
    chunks = [c for c in chunks if c.token_count >= min_chunk_size]
    if before - len(chunks):
        logger.debug(f"{source}: {before - len(chunks)} chunks descartados (< {min_chunk_size} tokens)")

    logger.info(f"{source}: {len(chunks)} chunks (estratégia: {strategy})")
    return chunks


def _chunk_by_heading(text: str, source: str) -> list[Chunk]:
    """
    Divide o texto por headings Markdown (# ## ### ####).

    Cada seção = 1 chunk. Inclui o heading pai no contexto do chunk filho
    para preservar hierarquia (ex: "2. Onboarding > 2.1 Documentos necessários").

    Args:
        text: Texto com marcadores Markdown de heading.
        source: Nome do documento.

    Returns:
        Lista de chunks por seção.
    """
    matches = list(_HEADING_PATTERN.finditer(text))
    if not matches:
        return []

    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []  # (level, title)

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()

        level = len(match.group(1))   # número de # = nível do heading
        title = match.group(2).strip()

        # Mantém stack de headings pai para breadcrumb
        heading_stack = [(l, t) for l, t in heading_stack if l < level]
        heading_stack.append((level, title))

        breadcrumb = " > ".join(t for _, t in heading_stack)

        chunk = Chunk(
            text=section_text,
            source=source,
            chunk_index=i,
            title=breadcrumb,
            metadata={
                "heading": title,
                "heading_level": level,
                "breadcrumb": breadcrumb,
                "strategy": "heading",
            },
        )
        chunks.append(chunk)

    return chunks


def _chunk_by_article(text: str, source: str) -> list[Chunk]:
    """Chunking por artigo jurídico (Art. N)."""
    matches = list(_ARTICLE_PATTERN.finditer(text))
    if not matches:
        return []

    chunks: list[Chunk] = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        article_text = text[start:end].strip()

        article_num = re.search(r"\d+", match.group())
        section = _extract_section_at(text, start)

        chunk = Chunk(
            text=article_text,
            source=source,
            chunk_index=i,
            title=f"{match.group().strip()} ({source})",
            metadata={
                "article": article_num.group() if article_num else None,
                "section": section,
                "strategy": "article",
            },
        )
        chunks.append(chunk)

    return chunks


def _chunk_by_fixed_size(text: str, source: str, chunk_size: int, overlap: int) -> list[Chunk]:
    """Chunking por tamanho fixo de tokens com overlap."""
    tokens = _TOKENIZER.encode(text)
    chunks: list[Chunk] = []
    step = max(1, chunk_size - overlap)
    i = 0
    idx = 0

    while i < len(tokens):
        window = tokens[i: i + chunk_size]
        chunk = Chunk(
            text=_TOKENIZER.decode(window),
            source=source,
            chunk_index=idx,
            metadata={"strategy": "fixed", "token_start": i},
        )
        chunks.append(chunk)
        i += step
        idx += 1

    return chunks


def _extract_section_at(text: str, position: int) -> Optional[str]:
    _SECTION_PATTERN = re.compile(r"(?m)^(TÍTULO|CAPÍTULO|SEÇÃO|SUBSEÇÃO)\s+[IVXLC\d]+", re.IGNORECASE)
    matches = list(_SECTION_PATTERN.finditer(text[:position]))
    return matches[-1].group().strip() if matches else None
