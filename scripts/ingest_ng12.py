#!/usr/bin/env python3
"""CLI tool to ingest NG12 PDF into vector store."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tqdm import tqdm

from src.config import get_settings
from src.ingest.chunker import chunk_pages, get_section_stats
from src.ingest.pdf_parser import parse_pdf
from src.llm.embedding_cache import EmbeddingCache
from src.llm.gemini_client import GeminiClient
from src.rag.vector_store import VectorStore


def main() -> None:
    """Main ingestion workflow."""
    settings = get_settings()
    pdf_path = settings.pdf_file_path
    chroma_path = settings.chroma_path
    collection_name = settings.chroma_collection_name

    # Initialize components with caching enabled
    client = GeminiClient(settings.openrouter_api_key, use_cache=True)
    store = VectorStore(chroma_path, collection_name)

    # Check if already populated
    if store.collection_exists():
        print(f"Collection '{collection_name}' already exists with {store.count()} documents.")
        print("Skipping ingestion. To re-ingest, delete the collection first.")
        return

    print("=" * 60)
    print("NG12 PDF Ingestion Pipeline")
    print("=" * 60)

    # Step 1: Parse PDF
    print("\n📄 Parsing PDF...")
    pages = parse_pdf(pdf_path)
    print(f"✓ Parsed {len(pages)} pages")

    # Step 2: Chunk pages
    print("\n✂️  Chunking text...")
    chunks = chunk_pages(pages)
    print(f"✓ Created {len(chunks)} chunks")

    # Display section statistics
    stats = get_section_stats(chunks)
    print("\n📊 Section breakdown:")
    for section, info in sorted(stats.items()):
        print(f"   • {section}: {info['count']} chunks ({info['type']}, {info['page_count']} pages)")

    # Step 3: Generate embeddings (with cache)
    print("\n🔢 Generating embeddings (cached)...")
    texts = [c.text for c in chunks]
    all_embeddings = client.embed(texts)  # Cache handled internally

    print(f"✓ Generated {len(all_embeddings)} embeddings")

    # Step 4: Store in ChromaDB
    print("\n💾 Storing in ChromaDB...")
    chunk_ids = [c.chunk_id for c in chunks]
    texts = [c.text for c in chunks]
    metadatas = [c.metadata for c in chunks]

    store.add_documents(
        chunk_ids=chunk_ids,
        texts=texts,
        embeddings=all_embeddings,
        metadatas=metadatas,
    )

    print(f"✓ Stored {len(chunks)} documents in collection '{collection_name}'")
    print("\n" + "=" * 60)
    print("Ingestion complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
