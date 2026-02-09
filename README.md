# Clinical Decision Support Agent

A FastAPI service that provides AI-powered cancer risk assessment based on NICE NG12 guidelines. The system combines structured patient data with unstructured clinical guidelines using a RAG (Retrieval-Augmented Generation) pipeline.

## Features

- **Risk Assessment**: Evaluate patients against NG12 cancer recognition and referral guidelines
- **Conversational Chat**: Query guidelines interactively with conversation memory
- **Structured Citations**: All responses include specific NG12 page references
- **Gradio UI**: User-friendly web interface with two tabs (Assessment + Chat)

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│   Gradio    │────▶│   FastAPI    │────▶│  RAG Pipeline   │
│     UI      │     │   Service    │     │ (Gemini +       │
└─────────────┘     └──────────────┘     │  ChromaDB)      │
                                         └─────────────────┘
                                                  │
                       ┌─────────────┐           │
                       │  patients   │◀──────────┘
                       │   .json     │
                       └─────────────┘
```

## Prerequisites

- Docker Desktop
- OpenRouter API key (for Gemini model access)

## Deployment (Docker - Recommended)

This application is designed to run entirely in Docker containers. All dependencies, including the NG12 PDF ingestion and vector database setup, are handled automatically.

### 1. Environment Setup

Create a `.env` file with your API key:

```bash
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Optional environment variables (with defaults):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_MODEL` | `google/gemini-2.5-flash` | LLM model for generation |
| `EMBEDDING_MODEL` | `google/gemini-embedding-001` | Model for embeddings |
| `CHROMA_COLLECTION_NAME` | `ng12_guidelines` | Vector store collection |
| `API_PORT` | `8000` | API service port |
| `GRADIO_PORT` | `7860` | Gradio UI port |

### 2. Build and Start

```bash
# Build and start all services
docker-compose up --build -d

# View logs
docker-compose logs -f

# Check service health
docker-compose ps
```

The first startup will automatically:
- Download and process the NG12 PDF
- Generate embeddings (cached for subsequent runs)
- Populate the ChromaDB vector store

### 3. Access the Application

| Service | URL | Description |
|---------|-----|-------------|
| Gradio UI | http://localhost:7860 | Main user interface |
| API | http://localhost:8000 | REST API endpoint |
| API Docs | http://localhost:8000/docs | Swagger/OpenAPI documentation |
| Health Check | http://localhost:8000/health | Service health status |

### 4. Stop the Application

```bash
docker-compose down

# To remove all data (including vector DB):
docker-compose down -v
```

## Local Development (Optional)

For development without Docker:

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENROUTER_API_KEY="your-api-key"

# Ingest NG12 guidelines (first time only)
python -m scripts.ingest_ng12

# Run the API
uvicorn src.api.main:app --reload --port 8000

# Run the UI (in another terminal)
python -m src.ui.gradio_app
```

## API Endpoints

### Assessment
- `GET /assess/patients` - List all patients
- `POST /assess/{patient_id}` - Assess patient cancer risk

### Chat
- `POST /chat` - Send message to chat
- `GET /chat/{session_id}/history` - Get conversation history
- `DELETE /chat/{session_id}` - Clear session

### Health
- `GET /health` - Service health check

## Example Usage

### Assess a Patient
```bash
curl -X POST http://localhost:8000/assess/PT-101
```

### Chat Query
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123", "message": "What are lung cancer referral criteria?"}'
```

## Project Structure

```
.
├── src/
│   ├── api/              # FastAPI application
│   │   ├── main.py       # App factory
│   │   └── routers/      # API endpoints
│   ├── data/             # Data models and patient service
│   ├── llm/              # Gemini/OpenRouter client
│   ├── rag/              # Vector store and RAG pipeline
│   └── ui/               # Gradio interface
├── data/
│   ├── patients.json     # Patient records
│   └── *.pdf             # NG12 guidelines PDF
├── scripts/
│   └── ingest_ng12.py    # PDF ingestion script
├── tests/                # Test suite
├── chroma_db/            # Vector database (Docker volume)
├── data/.embedding_cache/# Embedding cache (Docker volume)
├── Dockerfile            # Multi-stage Docker build
├── docker-compose.yml    # Service orchestration
├── requirements.txt      # Python dependencies
└── .env                  # Environment variables (not committed)
```

**Docker Volumes:**
- `chroma_data` - Persistent ChromaDB vector store
- `./data/.embedding_cache` - Cached embeddings to avoid regeneration

## Troubleshooting

### Container won't start
```bash
# Check logs
docker-compose logs api
docker-compose logs gradio

# Verify environment variable is set
echo $OPENROUTER_API_KEY
```

### Ingestion fails (first startup)
The NG12 PDF must be placed in `data/` directory before building. Check:
```bash
ls -la data/*.pdf
```

### Vector store issues
Reset the vector database:
```bash
docker-compose down -v
docker-compose up --build -d
```

### Port already in use
Change ports in `.env`:
```bash
API_PORT=8001
GRADIO_PORT=7861
```

## License

This is a demonstration project for clinical decision support research.
