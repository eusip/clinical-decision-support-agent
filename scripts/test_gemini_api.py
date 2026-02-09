#!/usr/bin/env python3
"""Test script to verify Gemini API key and model access."""
import os
import sys
from pathlib import Path

# Load .env if present
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, _, value = line.strip().partition("=")
                os.environ.setdefault(key, value)

def test_embeddings():
    """Test gemini-embedding-001 model."""
    print("\n" + "="*60)
    print("TEST 1: Embedding Model (gemini-embedding-001)")
    print("="*60)

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print("❌ google-genai SDK not installed")
        print("   Run: pip install google-genai")
        return False

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("❌ GEMINI_API_KEY not set")
        print("   Set it via: export GEMINI_API_KEY='your_key_here'")
        return False

    print(f"✓ API Key found: {api_key[:8]}...{api_key[-4:]}")

    try:
        client = genai.Client()

        test_text = "Lung cancer: urgent referral for persistent cough > 3 weeks."
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=test_text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
        )

        embedding = result.embeddings[0].values
        print(f"✓ Embedding generated successfully")
        print(f"  - Vector dimension: {len(embedding)}")
        print(f"  - First 5 values: {embedding[:5]}")
        return True

    except Exception as e:
        print(f"❌ Embedding test failed: {e}")
        return False


def test_reasoning():
    """Test gemini-2.5-pro model."""
    print("\n" + "="*60)
    print("TEST 2: Reasoning Model (gemini-2.5-pro)")
    print("="*60)

    try:
        from google import genai
    except ImportError:
        print("❌ google-genai SDK not installed")
        return False

    try:
        client = genai.Client()

        response = client.models.generate_content(
            model="gemini-2.5-pro",
            contents="Say 'OK' if you can hear me."
        )

        print(f"✓ Model responded successfully")
        print(f"  - Response: {response.text[:100]}")
        return True

    except Exception as e:
        print(f"❌ Reasoning test failed: {e}")
        return False


def main():
    print("🔍 Gemini API Key Test Suite")
    print("Testing against Google AI Studio API")

    embedding_ok = test_embeddings()
    reasoning_ok = test_reasoning()

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    if embedding_ok and reasoning_ok:
        print("✅ All tests passed! API key is valid and models are accessible.")
        print("\nYou can proceed with the implementation plan.")
        return 0
    else:
        print("❌ Some tests failed. Please check:")
        if not embedding_ok:
            print("  - Embedding model access")
        if not reasoning_ok:
            print("  - Reasoning model access")
        print("\nCommon issues:")
        print("  1. Invalid or expired API key")
        print("  2. API key not set in environment")
        print("  3. Network connectivity issues")
        print("  4. Model not available in your region")
        return 1


if __name__ == "__main__":
    sys.exit(main())
