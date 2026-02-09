"""FastAPI application factory with lifespan management."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import assessment, chat
from src.config import get_settings
from src.rag.vector_store import VectorStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    # Startup: Verify vector store exists
    settings = get_settings()
    store = VectorStore(settings.chroma_path, settings.chroma_collection_name)

    if not store.collection_exists():
        print("⚠️  Warning: Vector store is empty. Run: python -m scripts.ingest_ng12")
    else:
        print(f"✓ Vector store ready with {store.count()} documents")

    yield

    # Shutdown: Cleanup (if needed)
    print("Shutting down...")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="Clinical Decision Support Agent",
        description="NG12 Cancer Risk Assessment API",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(assessment.router)
    app.include_router(chat.router)

    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {"status": "healthy"}

    return app


app = create_app()
