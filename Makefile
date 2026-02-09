.PHONY: help build up down test test-unit test-integration logs clean

# Default target
help:
	@echo "Clinical Decision Support Agent - Make Commands"
	@echo "=============================================="
	@echo ""
	@echo "Docker Commands:"
	@echo "  make build          - Build Docker images"
	@echo "  make up             - Start services with docker-compose"
	@echo "  make down           - Stop and remove containers"
	@echo "  make logs           - View container logs"
	@echo ""
	@echo "Testing Commands:"
	@echo "  make test           - Run all tests"
	@echo "  make test-unit      - Run unit tests only"
	@echo "  make test-integration - Run integration tests"
	@echo "  make coverage       - Run tests with coverage report"
	@echo ""
	@echo "Development Commands:"
	@echo "  make dev            - Start development server (local)"
	@echo "  make ingest         - Run NG12 PDF ingestion"
	@echo "  make clean          - Remove Docker volumes and cache"

# Docker commands
build:
	docker-compose build

up:
	docker-compose up -d

down:
	docker-compose down

logs:
	docker-compose logs -f

# Testing
test:
	pytest tests/ -v

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

test-e2e:
	RUN_E2E_TESTS=1 pytest tests/integration/test_rag_end_to_end.py -v

coverage:
	pytest tests/ --cov=src --cov-report=html --cov-fail-under=80

# Development
dev:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

ingest:
	python -m scripts.ingest_ng12

ui:
	python -m src.ui.gradio_app

# Cleanup
clean:
	docker-compose down -v
	rm -rf chroma_db data/.embedding_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
