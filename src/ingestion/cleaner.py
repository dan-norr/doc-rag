"""
cleaner.py - Normalização e limpeza de texto jurídico brasileiro.

Remove cabeçalhos/rodapés repetidos, normaliza encoding e espaçamentos,
preservando a estrutura hierárquica do documento (artigos, parágrafos, incisos).
"""

import logging
import re

logger = logging.getLogger(__name__)

# Padrões de rodapé/cabeçalho comuns em Diário Oficial e PDFs jurídicos
_HEADER_FOOTER_PATTERNS: list[re.Pattern] = [
    re.compile(r"(?m)^Página\s+\d+\s+de\s+\d+\s*$"),
    re.compile(r"(?m)^\s*-\s*\d+\s*-\s*$"),                   # "- 42 -"
    re.compile(r"(?m)^D\.O\.U\.\s*[-–]\s*.+$"),                # "D.O.U. - Seção 1 - ..."
    re.compile(r"(?m)^Diário Oficial da União.*$"),
    re.compile(r"(?m)^\s*DIÁRIO OFICIAL\b.*$", re.IGNORECASE),
    re.compile(r"(?m)^Presidência da República.*$", re.IGNORECASE),
    re.compile(r"(?m)^www\.planalto\.gov\.br.*$", re.IGNORECASE),
    re.compile(r"(?m)^\s*\d{1,3}\s*$"),                        # linhas só com número de página
]

# Caracteres especiais que surgem de OCR ou encoding ruim
_CHAR_NORMALIZATION: list[tuple[str, str]] = [
    ("\xa0", " "),      # non-breaking space
    ("\u2019", "'"),    # right single quotation
    ("\u2018", "'"),    # left single quotation
    ("\u201c", '"'),    # left double quotation
    ("\u201d", '"'),    # right double quotation
    ("\u2013", "-"),    # en-dash
    ("\u2014", "-"),    # em-dash (travessão)
    ("\ufeff", ""),     # BOM
    ("\x00", ""),       # null bytes
]


def clean(text: str) -> str:
    """
    Limpa e normaliza o texto jurídico extraído de um documento.

    Etapas:
        1. Normalização de caracteres especiais
        2. Remoção de cabeçalhos e rodapés repetidos
        3. Remoção de linhas em branco redundantes
        4. Normalização de espaços intra-linha

    Args:
        text: Texto bruto extraído pelo loader.

    Returns:
        Texto limpo e normalizado, pronto para chunking.
    """
    original_len = len(text)

    text = _normalize_chars(text)
    text = _remove_headers_footers(text)
    text = _normalize_whitespace(text)

    logger.debug(f"Limpeza: {original_len} → {len(text)} chars ({100*(1-len(text)/original_len):.1f}% removido)")
    return text


def _normalize_chars(text: str) -> str:
    """Substitui caracteres especiais e de OCR por equivalentes ASCII/UTF-8 limpos."""
    for char, replacement in _CHAR_NORMALIZATION:
        text = text.replace(char, replacement)
    return text


def _remove_headers_footers(text: str) -> str:
    """Remove linhas de cabeçalho e rodapé por padrão regex."""
    for pattern in _HEADER_FOOTER_PATTERNS:
        text = pattern.sub("", text)
    return text


def _normalize_whitespace(text: str) -> str:
    """
    Normaliza espaçamento:
    - Remove espaços múltiplos intra-linha
    - Colapsa mais de 2 linhas em branco consecutivas para 1
    - Remove espaços no início/fim de linhas
    """
    # Normaliza espaços dentro de cada linha
    lines = text.split("\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]

    # Colapsa linhas em branco múltiplas
    result: list[str] = []
    blank_count = 0
    for line in lines:
        if line == "":
            blank_count += 1
            if blank_count <= 1:
                result.append(line)
        else:
            blank_count = 0
            result.append(line)

    return "\n".join(result).strip()
