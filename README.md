<div align="center">
  <img src="dashboard/assets/norr-logo.png" alt="Norr" width="56" />
  <h1>DocRAG</h1>
  <p><strong>RAG-powered internal document search, built from scratch.</strong><br>
  No LangChain. No LlamaIndex. Just Python, pgvector, and GPT-4o.</p>

  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white">
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white">
    <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-pgvector-336791?style=flat-square&logo=postgresql&logoColor=white">
    <img alt="OpenAI" src="https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=flat-square&logo=openai&logoColor=white">
    <img alt="License" src="https://img.shields.io/badge/License-Non--Commercial-red?style=flat-square">
  </p>

  <p>
    <a href="#english">English</a> &nbsp;|&nbsp;
    <a href="#portugues">Portugues</a>
  </p>
</div>

---

<a name="english"></a>

## English

### What is DocRAG?

DocRAG lets any company ask questions about their own internal documents - protocols, procedures, onboarding guides, policy manuals - and get accurate, sourced answers in natural language.

You upload a PDF, Word doc, or Markdown file. DocRAG reads it, understands its structure, and makes it searchable. Then anyone with an API key can ask "What is the vacation policy?" and get a precise answer with the exact source cited.

**No hallucinations about your company.** The model only answers from what is in your documents. If the answer is not there, it says so.

---

### The Problem

Most companies have their knowledge scattered across PDF files, Google Docs, Notion pages, and SharePoint folders. When someone needs to find a specific procedure or policy, they either:

- Spend 20 minutes reading the wrong documents
- Ask a colleague who also does not remember
- Give up and improvise

Search helps you find documents. DocRAG helps you find **answers inside documents**.

The difference matters. Traditional search returns the file. DocRAG reads the file for you, finds the relevant passage, and explains it in plain language.

---

### How It Works (Non-Technical)

Think of DocRAG like a very thorough librarian who has read every document in your company.

1. **You give the librarian your documents.** DocRAG reads them, breaks them into meaningful sections, and memorizes the meaning of each section - not just the words, but the concepts.

2. **You ask a question.** The librarian does not just search for keywords. They think about what your question *means* and look for sections that are semantically relevant - even if they use different words.

3. **The librarian double-checks.** Before answering, they re-read the top candidates and score them for relevance. Only the most relevant passages make it to the final answer.

4. **You get a sourced answer.** The librarian answers in plain language, tells you exactly which document and section they got it from, and never makes things up.

---

### How It Works (Technical)

DocRAG implements a two-stage RAG pipeline with no orchestration frameworks.

```
Document
   |
   +-- load()       PDF -> pdfplumber | DOCX -> python-docx | MD/TXT -> plain text
   +-- clean()      normalize whitespace, fix encoding artifacts
   +-- chunk()      heading-based (H1/H2/H3) for DOCX/MD
   |                article-based (Art. N) for legal PDFs
   |                fixed-size with overlap as fallback
   +-- embed()      OpenAI text-embedding-3-small (1536 dims, batched, SHA-256 cache)
   +-- upsert()     pgvector -- dedup by (company_id, chunk_hash)

Query
   |
   +-- embed()      same model, single vector
   +-- search()     cosine similarity via HNSW index, filtered by company_id
   +-- rerank()     GPT-4o-mini scores each chunk 0-10 (cross-encoder pattern)
   +-- generate()   GPT-4o with structured prompt -- citation mandatory
```

**Why two retrieval stages?**

The first stage (vector search) is fast but imprecise: it finds semantically nearby text based on embedding distance. The second stage (reranking) is slower but precise: it reads the query and each chunk *together* to evaluate true relevance. The combination delivers the speed of vector search with the accuracy of a cross-encoder, at roughly $0.0001 per query.

**Why no frameworks?**

Frameworks like LangChain abstract away the internals. When something breaks or behaves unexpectedly, you cannot reason about it. DocRAG is ~900 lines of typed Python across 10 modules. Every decision is explicit, every module has one responsibility, and every behaviour is testable without mocking an entire framework.

---

### Architecture

```
+------------------------------------------------------------------+
|                          DocRAG System                           |
|                                                                  |
|  +---------+     +------------------------------------------+   |
|  |Dashboard|---->|             FastAPI  :8000               |   |
|  | /dash   |     |                                          |   |
|  +---------+     |  POST /companies   POST /ingest          |   |
|                  |  POST /query        GET /documents        |   |
|  +---------+     |  POST /api-keys    DELETE /documents/{s} |   |
|  |  Client |---->|                                          |   |
|  |  (API)  |     |  X-API-Key --> SHA-256 --> company_id    |   |
|  +---------+     +-------------------+----------------------+   |
|                                      |                           |
|                  +-------------------v----------------------+    |
|                  |           DocRAGPipeline                 |    |
|                  |                                          |    |
|                  |  Ingestion      Retrieval   Generation   |    |
|                  |  ----------     ----------  ----------   |    |
|                  |  loader.py      retriever   prompt       |    |
|                  |  cleaner.py     reranker    generator    |    |
|                  |  chunker.py                              |    |
|                  |  generator (embed)                       |    |
|                  +-------------------+----------------------+    |
|                                      |                           |
|                  +-------------------v----------------------+    |
|                  |       PostgreSQL + pgvector               |    |
|                  |                                          |    |
|                  |  companies   api_keys   documents        |    |
|                  |                        +-- embedding     |    |
|                  |                            vector(1536)  |    |
|                  |              HNSW index (cosine)         |    |
|                  +------------------------------------------+    |
+------------------------------------------------------------------+
```

---

### Stack

| Layer | Technology | Why |
|---|---|---|
| API | FastAPI + Uvicorn | Async, typed, auto-generated docs |
| Embeddings | OpenAI `text-embedding-3-small` | 1536 dims, cost-effective |
| Generation | OpenAI `gpt-4o` | Best accuracy, citation compliance |
| Reranking | OpenAI `gpt-4o-mini` | Cross-encoder pattern, minimal cost |
| Vector store | PostgreSQL + pgvector | HNSW index, no extra infrastructure |
| PDF parsing | pdfplumber | Reliable multi-column text extraction |
| DOCX parsing | python-docx | Preserves heading hierarchy |
| Chunking | Custom (heading / article / fixed) | No framework dependency |
| Auth | SHA-256 hashed API keys | Plain keys never stored |
| Retry | tenacity | Exponential backoff for OpenAI rate limits |
| Cache | Local JSON (SHA-256 keyed) | Skip re-embedding unchanged chunks |

---

### Multi-Tenancy

Every row in the database carries a `company_id`. API keys are SHA-256 hashed before storage - the plain text key is returned only once, at creation time. Every query, ingest operation, and document listing is filtered by the resolved `company_id`. Tenants are fully isolated at the database level with no cross-tenant data leakage possible through the API.

```
POST /companies  -->  creates company + returns api_key (shown once)
X-API-Key: dr_xxx  -->  resolves to company_id  -->  all queries filtered
```

---

### Project Structure

```
lexrag/
+-- src/
|   +-- ingestion/
|   |   +-- loader.py          PDF, DOCX, MD, TXT loading
|   |   +-- cleaner.py         text normalization
|   |   +-- chunker.py         heading / article / fixed chunking
|   +-- embeddings/
|   |   +-- generator.py       OpenAI batch embedding + local SHA-256 cache
|   |   +-- store.py           pgvector CRUD + company/key management
|   +-- retrieval/
|   |   +-- retriever.py       cosine similarity search (tenant-filtered)
|   |   +-- reranker.py        GPT-4o-mini cross-encoder scoring
|   +-- generation/
|   |   +-- prompt_builder.py  structured context + mandatory citation prompt
|   |   +-- generator.py       GPT-4o response + cost estimation
|   +-- pipeline.py            orchestrates all stages
|   +-- api.py                 FastAPI endpoints + auth middleware
+-- db/
|   +-- schema.sql             PostgreSQL schema with HNSW index
+-- dashboard/
|   +-- index.html             single-file web UI (Norr design system)
|   +-- assets/                logo, favicon
+-- tests/                     43 unit tests (fully mocked)
+-- config.yaml                model, chunking, retrieval parameters
+-- docker-compose.yml         PostgreSQL + pgvector
+-- Makefile                   dev workflow commands
+-- requirements.txt
```

---

### Quick Start

**Prerequisites:** Python 3.11+, Docker, OpenAI API key.

**1. Start the database**

```bash
docker compose up -d
```

**2. Create a virtual environment**

```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

**3. Configure environment variables**

```bash
cp .env.example .env
# Edit .env and fill in OPENAI_API_KEY
```

**4. Apply the schema**

```bash
make db-init
# or directly:
# psql postgresql://lexrag:lexrag@localhost:5432/lexrag -f db/schema.sql
```

**5. Start the API**

```bash
make run
# or: uvicorn src.api:app --host 0.0.0.0 --port 8000
```

**6. Open the dashboard**

```
http://localhost:8000/dashboard
```

---

### API Reference

All authenticated endpoints require the `X-API-Key` header.

#### Create a company

```http
POST /companies
Content-Type: application/json

{
  "name": "Acme Corp",
  "slug": "acme-corp"
}
```

Returns `api_key` - **save it, it is shown only once.**

#### Ingest a document

```http
POST /ingest
X-API-Key: dr_your_key_here
Content-Type: multipart/form-data

file: <your PDF / DOCX / MD / TXT>
```

#### Query

```http
POST /query
X-API-Key: dr_your_key_here
Content-Type: application/json

{
  "question": "What is the onboarding procedure for new employees?",
  "top_k": 5,
  "similarity_threshold": 0.45
}
```

Response:

```json
{
  "answer": "According to the HR Manual (section 2.1 Onboarding)...",
  "sources": [
    { "law": "HR Manual", "article": "2.1 Onboarding", "similarity": 0.82 }
  ],
  "chunks_used": 3,
  "latency_ms": 1240,
  "tokens_used": { "prompt": 890, "completion": 210 },
  "estimated_cost_usd": 0.0038
}
```

#### Other endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | System status (pgvector, model) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{source}` | Remove document and all its chunks |
| `POST` | `/api-keys` | Generate additional API key |
| `GET` | `/dashboard` | Web UI |
| `GET` | `/docs` | Swagger UI |

---

### Configuration

All tuneable parameters live in `config.yaml`:

```yaml
openai:
  embedding_model: text-embedding-3-small
  generation_model: gpt-4o
  temperature: 0.0        # deterministic answers
  max_tokens: 1500
  batch_size: 100         # chunks per embedding call
  max_retries: 3
  retry_base_delay: 1.0   # seconds, exponential backoff

chunking:
  strategy: heading       # heading | article | fixed
  chunk_size: 1000        # tokens (fixed-size fallback)
  overlap: 100
  min_chunk_size: 50      # smaller chunks are discarded

retrieval:
  top_k: 5                # candidates passed to reranker
  similarity_threshold: 0.45
  rerank_top_n: 3         # final chunks after reranking
```

---

### Running Tests

```bash
make test
# or: pytest tests/ -v --cov=src
```

43 unit tests, fully mocked. No database or OpenAI credentials required to run the test suite.

---

### Design Decisions

**Heading-based chunking.** Fixed-size chunking splits sentences arbitrarily. A procedure step split across two chunks loses context. Heading-based chunking treats each section as one semantic unit - the natural boundary in corporate documents like SOPs, HR manuals, and policy guides.

**Two-stage retrieval.** Cosine similarity retrieves the most nearby vectors, not necessarily the most useful answers. Reranking with a cross-encoder pattern (query and chunk evaluated together) catches cases where a passage is contextually relevant but expressed differently. The combined approach costs ~$0.0001 per query.

**No orchestration framework.** The full pipeline is ~900 lines of typed, documented Python. Every module has a single responsibility. Adding a new document type, swapping the embedding model, or changing the chunking strategy requires editing exactly one file.

**SHA-256 API keys.** Keys are generated with `secrets.token_urlsafe(32)`. Only the SHA-256 hash is stored. A database breach exposes hashes, not usable credentials.

---

<a name="portugues"></a>

---

## Português

### O que é o DocRAG?

O DocRAG permite que qualquer empresa faça perguntas sobre seus próprios documentos internos - protocolos, procedimentos, guias de onboarding, manuais de política - e receba respostas precisas e fundamentadas em linguagem natural.

Você faz upload de um PDF, documento Word ou Markdown. O DocRAG lê, entende a estrutura e torna o conteúdo consultável. Então qualquer pessoa com uma API key pode perguntar "Qual é a política de férias?" e receber uma resposta precisa com a fonte exata citada.

**Sem alucinações sobre a sua empresa.** O modelo só responde com base no que está nos seus documentos. Se a resposta não estiver lá, ele diz isso.

---

### O Problema

A maioria das empresas tem seu conhecimento espalhado entre arquivos PDF, Google Docs, páginas Notion e pastas SharePoint. Quando alguém precisa encontrar um procedimento ou política específica, geralmente:

- Passa 20 minutos lendo os documentos errados
- Pergunta para um colega que também não lembra
- Desiste e improvisa

Busca ajuda a encontrar documentos. O DocRAG ajuda a encontrar **respostas dentro dos documentos**.

A diferença importa. Busca tradicional retorna o arquivo. O DocRAG lê o arquivo por você, encontra o trecho relevante e explica em linguagem simples.

---

### Como Funciona (Não Técnico)

Pense no DocRAG como um bibliotecário muito dedicado que leu todos os documentos da sua empresa.

1. **Você entrega os documentos.** O DocRAG os lê, divide em seções com significado e memoriza o sentido de cada uma - não apenas as palavras, mas os conceitos.

2. **Você faz uma pergunta.** O bibliotecário não busca palavras-chave. Ele pensa no que sua pergunta *significa* e procura seções semanticamente relevantes - mesmo que usem palavras diferentes.

3. **O bibliotecário confere novamente.** Antes de responder, ele re-lê os melhores candidatos e avalia cada um. Só os mais relevantes chegam a resposta final.

4. **Você recebe uma resposta com fonte.** O bibliotecário responde em linguagem simples, diz exatamente de qual documento e seção veio a informação, e nunca inventa nada.

---

### Como Funciona (Técnico)

O DocRAG implementa um pipeline RAG em dois estágios, sem frameworks de orquestração.

```
Documento
   |
   +-- load()       PDF -> pdfplumber | DOCX -> python-docx | MD/TXT -> texto simples
   +-- clean()      normaliza espaços, corrige artefatos de encoding
   +-- chunk()      por heading (H1/H2/H3) para DOCX/MD
   |                por artigo (Art. N) para PDFs jurídicos
   |                tamanho fixo com overlap como fallback
   +-- embed()      OpenAI text-embedding-3-small (1536 dims, batched, cache SHA-256)
   +-- upsert()     pgvector -- dedup por (company_id, chunk_hash)

Consulta
   |
   +-- embed()      mesmo modelo, vetor único
   +-- search()     similaridade cosseno via índice HNSW, filtrado por company_id
   +-- rerank()     GPT-4o-mini pontua cada chunk de 0 a 10 (padrão cross-encoder)
   +-- generate()   GPT-4o com prompt estruturado -- citação obrigatória
```

**Por que dois estágios de recuperação?**

O primeiro estágio (busca vetorial) é rápido mas impreciso: encontra textos semanticamente próximos por distância de embedding. O segundo estágio (reranking) é mais lento, porém preciso: lê a pergunta e cada chunk *juntos* para avaliar relevância real. A combinação entrega a velocidade da busca vetorial com a precisão de um cross-encoder, a um custo de ~$0,0001 por consulta.

**Por que sem frameworks?**

Frameworks como LangChain abstraem os detalhes internos. Quando algo quebra ou se comporta de forma inesperada, fica difícil raciocinar sobre o problema. O DocRAG tem ~900 linhas de Python tipado em 10 módulos. Cada decisão é explícita, cada módulo tem uma única responsabilidade, e cada comportamento é testável sem precisar mockar um framework inteiro.

---

### Tecnologias

| Camada | Tecnologia | Motivo |
|---|---|---|
| API | FastAPI + Uvicorn | Async, tipado, docs automáticos |
| Embeddings | OpenAI `text-embedding-3-small` | 1536 dims, custo-benefício |
| Geração | OpenAI `gpt-4o` | Melhor precisão, respeita citações |
| Reranking | OpenAI `gpt-4o-mini` | Padrão cross-encoder, custo baixo |
| Vector store | PostgreSQL + pgvector | Índice HNSW, sem infra adicional |
| PDF | pdfplumber | Extracao de texto confiavel |
| DOCX | python-docx | Preserva hierarquia de headings |
| Chunking | Customizado (heading/artigo/fixo) | Sem dependencia de framework |
| Autenticacao | API keys com hash SHA-256 | Keys nunca armazenadas em texto simples |
| Retry | tenacity | Backoff exponencial para raté limits |
| Cache | JSON local (chave SHA-256) | Evita re-embedding de chunks inalterados |

---

### Multi-Tenancy

Todos os registros no banco carregam um `company_id`. API keys são armazenadas apenas como hash SHA-256 - a key em texto simples é retornada uma única vez, na criação. Toda consulta, ingestão e listagem de documentos é filtrada pelo `company_id` resolvido. Os tenants são completamente isolados em nível de banco de dados.

---

### Início Rapido

**Pre-requisitos:** Python 3.11+, Docker, chave de API OpenAI.

**1. Subir o banco**

```bash
docker compose up -d
```

**2. Criar e ativar ambiente virtual**

```bash
python -m venv .venv

# Windows:
.venv\Scripts\activaté
# macOS/Linux:
source .venv/bin/activaté

pip install -r requirements.txt
```

**3. Configurar variaveis de ambiente**

```bash
cp .env.example .env
# Editar .env e adicionar OPENAI_API_KEY
```

**4. Aplicar o schema**

```bash
make db-init
```

**5. Iniciar a API**

```bash
make run
```

**6. Abrir o dashboard**

```
http://localhost:8000/dashboard
```

---

### Decisoes de Design

**Chunking por heading vs. tamanho fixo.** Chunking por tamanho fixo divide frases arbitrariamente. Uma etapa de procedimento dividida em dois chunks perde contexto. Chunking por heading trata cada seção como uma unidade semantica - a fronteira natural de documentos corporativos como SOPs, manuais de RH e guias de política.

**Recuperação em dois estágios.** Similaridade cosseno recupera vetores próximos, não necessariamente as respostas mais úteis. O reranking com padrão cross-encoder captura casos em que um trecho é relevante em significado mas expressó de forma diferente. O custo combinado e ~$0,0001 por consulta.

**Sem framework de orquestração.** O pipeline completo tem ~900 linhas de Python tipado e documentado. Cada módulo tem uma única responsabilidade. Adicionar um novo tipo de documento, trocar o modelo de embedding ou mudar a estrategia de chunking requer editar exatamente um arquivo.

**API keys com SHA-256.** Keys geradas com `secrets.token_urlsafe(32)`. Apenas o hash SHA-256 é armazenado. Uma violação de banco expoe hashes, não credenciais utilizaveis.

---

### Testes

```bash
make test
# ou: pytest tests/ -v --cov=src
```

43 testes unitarios, completamente mockados. Não e necessario banco de dados nem credenciais OpenAI para rodar a suite.

---

## Licença

Este projeto esta licenciado sob a **Licença Não Comercial DocRAG**. Veja [LICENSE](LICENSE) para os termos completos.

Em resumo: você pode usar, estudar e modificar este software para fins pessoais, acadêmicos e não comerciais. O usó comercial requer permissao por escrito do autor.

---

<div align="center">
  <sub>Built by <a href="https://github.com/dan-norr">dan-norr</a> - portfolio project demonstrating end-to-end RAG architecture without orchestration frameworks.</sub>
</div>
