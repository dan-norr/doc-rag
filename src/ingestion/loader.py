"""
loader.py - Carrega documentos internos: PDF, .docx, .md e .txt.

Cada formato preserva estrutura de headings para o chunker por heading.
"""

import logging
from pathlib import Path
from typing import Iterator

import pdfplumber

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}


def load_file(file_path: Path) -> str:
    """
    Carrega um documento e retorna texto bruto extraído.

    Args:
        file_path: Caminho ao arquivo.

    Returns:
        Texto extraído preservando estrutura de headings quando possível.

    Raises:
        ValueError: Formato não suportado.
        FileNotFoundError: Arquivo não existe.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return _load_pdf(file_path)
    elif suffix in {".txt", ".md"}:
        return _load_text(file_path)
    elif suffix == ".docx":
        return _load_docx(file_path)
    else:
        raise ValueError(f"Formato não suportado: {suffix}. Use {SUPPORTED_EXTENSIONS}")


def _load_pdf(file_path: Path) -> str:
    pages: list[str] = []
    with pdfplumber.open(file_path) as pdf:
        logger.info(f"PDF {file_path.name}: {len(pdf.pages)} páginas")
        for i, page in enumerate(pdf.pages):
            text = page.extract_text(layout=True)
            if text:
                pages.append(text)
            else:
                logger.debug(f"Página {i + 1} sem texto extraível")
    full_text = "\n".join(pages)
    logger.info(f"Extraídos {len(full_text)} chars de {file_path.name}")
    return full_text


def _load_text(file_path: Path) -> str:
    """Lê .txt e .md com detecção de encoding."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            text = file_path.read_text(encoding=encoding)
            logger.info(f"Lido {file_path.name} ({encoding}, {len(text)} chars)")
            return text
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Não foi possível decodificar {file_path.name}")


def _load_docx(file_path: Path) -> str:
    """
    Extrai texto de .docx preservando hierarquia de headings.

    Headings viram marcadores Markdown (# ## ###) para que o chunker
    por heading funcione uniformemente em todos os formatos.
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError("Instale python-docx: pip install python-docx")

    doc = Document(str(file_path))
    lines: list[str] = []

    for para in doc.paragraphs:
        style = para.style.name.lower()
        text = para.text.strip()
        if not text:
            continue

        if "heading 1" in style:
            lines.append(f"# {text}")
        elif "heading 2" in style:
            lines.append(f"## {text}")
        elif "heading 3" in style:
            lines.append(f"### {text}")
        elif "heading" in style:
            lines.append(f"#### {text}")
        else:
            lines.append(text)

    result = "\n\n".join(lines)
    logger.info(f"Extraídos {len(result)} chars de {file_path.name} ({len(doc.paragraphs)} parágrafos)")
    return result


def load_directory(directory: Path) -> Iterator[tuple[Path, str]]:
    """
    Itera sobre todos os documentos suportados em um diretório.

    Args:
        directory: Diretório com os documentos da empresa.

    Yields:
        Tupla (caminho_do_arquivo, texto_extraído).
    """
    files = [f for f in directory.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS]

    if not files:
        logger.warning(f"Nenhum arquivo suportado em {directory}. Formatos: {SUPPORTED_EXTENSIONS}")
        return

    logger.info(f"Encontrados {len(files)} arquivos em {directory}")
    for file_path in sorted(files):
        try:
            text = load_file(file_path)
            yield file_path, text
        except Exception as e:
            logger.error(f"Erro ao carregar {file_path.name}: {e}")
