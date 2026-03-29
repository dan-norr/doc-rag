.PHONY: setup ingest api dashboard test all clean

PYTHON := python
SRC := src

# Sobe PostgreSQL + pgvector via Docker Compose
setup:
	docker compose up -d
	@echo "Aguardando banco ficar saudável..."
	@until docker compose exec postgres pg_isready -U lexrag; do sleep 1; done
	@echo "PostgreSQL + pgvector prontos."

# Processa e indexa todos os documentos em data/raw/
ingest:
	$(PYTHON) -m $(SRC).pipeline ingest --dir data/raw

# Inicia FastAPI em localhost:8000
api:
	uvicorn $(SRC).api:app --host 0.0.0.0 --port 8000 --reload

# Dashboard disponível em localhost:8000/dashboard (serve junto com a API)
dashboard: api

# Roda suite de testes
test:
	pytest tests/ -v --cov=$(SRC) --cov-report=term-missing

# Setup completo: sobe banco → ingere → inicia API + dashboard
all: setup ingest
	@echo "Iniciando API e dashboard em paralelo..."
	uvicorn $(SRC).api:app --host 0.0.0.0 --port 8000 & \
	streamlit run dashboard/app.py --server.port 8501

# Derruba containers e limpa volumes
clean:
	docker compose down -v
