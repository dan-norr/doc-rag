"""
api.py - DocRAG REST API com autenticação por API key e multi-tenancy.

Endpoints públicos:
  GET  /health
  GET  /dashboard
  POST /companies          - cria empresa + gera primeira API key

Endpoints autenticados (X-API-Key):
  POST /query              - consulta RAG
  POST /ingest             - indexa documento
  GET  /documents          - lista documentos
  DELETE /documents/{src}  - remove documento
  POST /api-keys           - gera nova API key para a empresa
"""

import logging
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from fastapi import FastAPI, HTTPException, Header, UploadFile, File, Depends
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline import DocRAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="DocRAG",
    description="RAG para documentos internos de empresa - construído do zero, sem frameworks de orquestração.",
    version="2.0.0",
)

_pipeline: Optional[DocRAGPipeline] = None
_DASHBOARD_HTML = Path(__file__).parent.parent / "dashboard" / "index.html"
_ASSETS_PATH = Path(__file__).parent.parent / "dashboard" / "assets"

if _ASSETS_PATH.exists():
    app.mount("/static", StaticFiles(directory=str(_ASSETS_PATH)), name="static")


def get_pipeline() -> DocRAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = DocRAGPipeline()
    return _pipeline


# ── Auth dependency ───────────────────────────────────────────────────────────

def require_company(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    pipeline: DocRAGPipeline = Depends(get_pipeline),
) -> str:
    """
    Resolve X-API-Key para company_id.
    Retorna company_id ou lança 401.
    """
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Header X-API-Key obrigatório")
    company_id = pipeline.store.resolve_api_key(x_api_key)
    if not company_id:
        raise HTTPException(status_code=401, detail="API key inválida ou revogada")
    return company_id


# ── Request / Response Models ─────────────────────────────────────────────────

class CreateCompanyRequest(BaseModel):
    name: str = Field(..., min_length=2, description="Nome da empresa")
    slug: str = Field(..., min_length=2, pattern=r"^[a-z0-9\-]+$", description="Slug único (ex: acme-corp)")


class CreateCompanyResponse(BaseModel):
    company_id: str
    name: str
    slug: str
    api_key: str
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: Optional[int] = Field(None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    chunks_used: int
    latency_ms: int
    tokens_used: dict[str, int]
    estimated_cost_usd: float


class IngestResponse(BaseModel):
    message: str
    source: str
    chunks_generated: int
    chunks_inserted: int


class DocumentInfo(BaseModel):
    source: str
    chunk_count: int
    indexed_at: str


class ApiKeyResponse(BaseModel):
    api_key: str
    label: str
    message: str


# ── Endpoints públicos ────────────────────────────────────────────────────────

@app.get("/dashboard", response_class=HTMLResponse, tags=["System"], include_in_schema=False)
def dashboard():
    return HTMLResponse(_DASHBOARD_HTML.read_text(encoding="utf-8"))


@app.get("/health", tags=["System"])
def health_check(pipeline: DocRAGPipeline = Depends(get_pipeline)):
    pgvector_ok = pipeline.store.health_check()
    return {
        "status": "ok" if pgvector_ok else "degraded",
        "pgvector": pgvector_ok,
        "model": pipeline.cfg["openai"]["generation_model"],
        "version": "2.0.0",
    }


@app.post("/companies", response_model=CreateCompanyResponse, tags=["Empresas"])
def create_company(
    request: CreateCompanyRequest,
    pipeline: DocRAGPipeline = Depends(get_pipeline),
):
    """
    Cria uma nova empresa e retorna sua primeira API key.

    A key é retornada apenas nesta chamada - guarde-a com segurança.
    """
    existing = pipeline.store.get_company_by_slug(request.slug)
    if existing:
        raise HTTPException(status_code=409, detail=f"Slug '{request.slug}' já existe")

    company = pipeline.store.create_company(name=request.name, slug=request.slug)
    key_data = pipeline.store.create_api_key(
        company_id=str(company["id"]), label="default"
    )

    return CreateCompanyResponse(
        company_id=str(company["id"]),
        name=company["name"],
        slug=company["slug"],
        api_key=key_data["api_key"],
        message="Empresa criada. Guarde a API key - ela não será exibida novamente.",
    )


# ── Endpoints autenticados ────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse, tags=["RAG"])
def query(
    request: QueryRequest,
    company_id: str = Depends(require_company),
    pipeline: DocRAGPipeline = Depends(get_pipeline),
):
    """Consulta RAG nos documentos da sua empresa."""
    if request.top_k is not None:
        pipeline.retriever.top_k = request.top_k
    if request.similarity_threshold is not None:
        pipeline.retriever.similarity_threshold = request.similarity_threshold

    try:
        result = pipeline.query(request.question, company_id=company_id)
    except Exception as e:
        logger.error(f"Erro na query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    return QueryResponse(
        answer=result.answer,
        sources=result.sources,
        chunks_used=result.chunks_used,
        latency_ms=result.latency_ms,
        tokens_used=result.tokens_used,
        estimated_cost_usd=result.estimated_cost_usd,
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Documentos"])
async def ingest(
    file: UploadFile = File(...),
    company_id: str = Depends(require_company),
    pipeline: DocRAGPipeline = Depends(get_pipeline),
):
    """
    Indexa um documento (PDF, .docx, .md, .txt) para a sua empresa.

    O arquivo é processado, chunkeado e indexado automaticamente.
    """
    suffix = Path(file.filename).suffix.lower()
    from .ingestion.loader import SUPPORTED_EXTENSIONS
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Formato não suportado. Use: {SUPPORTED_EXTENSIONS}")

    upload_dir = Path("data/raw")
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / file.filename
    dest.write_bytes(await file.read())

    try:
        stats = pipeline.ingest_file(dest, company_id=company_id)
    except Exception as e:
        logger.error(f"Erro na ingestão: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(
        message=f"'{file.filename}' indexado com sucesso.",
        source=stats["source"],
        chunks_generated=stats["chunks_generated"],
        chunks_inserted=stats["chunks_inserted"],
    )


@app.get("/documents", response_model=list[DocumentInfo], tags=["Documentos"])
def list_documents(
    company_id: str = Depends(require_company),
    pipeline: DocRAGPipeline = Depends(get_pipeline),
):
    """Lista os documentos indexados da sua empresa."""
    return [
        DocumentInfo(
            source=d["source"],
            chunk_count=d["chunk_count"],
            indexed_at=str(d["indexed_at"]),
        )
        for d in pipeline.store.list_documents(company_id)
    ]


@app.delete("/documents/{source}", tags=["Documentos"])
def delete_document(
    source: str,
    company_id: str = Depends(require_company),
    pipeline: DocRAGPipeline = Depends(get_pipeline),
):
    """Remove um documento e seus chunks do índice."""
    deleted = pipeline.store.delete_document(source, company_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Documento '{source}' não encontrado")
    return {"message": f"{deleted} chunks de '{source}' removidos"}


@app.post("/api-keys", response_model=ApiKeyResponse, tags=["Empresas"])
def create_api_key(
    label: str = "default",
    company_id: str = Depends(require_company),
    pipeline: DocRAGPipeline = Depends(get_pipeline),
):
    """Gera uma nova API key para a sua empresa."""
    key_data = pipeline.store.create_api_key(company_id=company_id, label=label)
    return ApiKeyResponse(
        api_key=key_data["api_key"],
        label=key_data["label"],
        message="Nova API key gerada. Guarde-a com segurança.",
    )
