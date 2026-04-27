import asyncio
import os
from llm_client import UniversalLLMClient

async def test_groq_async():
    """Test standard async generation with Groq and an open-source model."""
    client = UniversalLLMClient(
        base_url="https://api.groq.com/openai/v1/chat/completions",
        api_key="GROQ_API_KEY",
        model="gpt-oss-120b",
        max_retries=2
    )

    payload = {
        "messages": [
            {"role": "user", "content": "Explain connection pooling in 2 sentences."}
        ],
        "temperature": 0.7,
        "max_tokens": 512
    }

    try:
        print("--- Testing agenerate (Groq ASYNC) ---")
        response_text = await client.agenerate(payload)
        print("Response received:\n", response_text)
    finally:
        await client.aclose()


def test_openai_sync():
    """Test standard sync generation with OpenAI."""
    client = UniversalLLMClient(
        base_url="https://api.openai.com/v1/chat/completions",
        api_key="OPENAI_API_KEY",
        model="gpt-5.2"
    )

    payload = {
        "messages": [
            {"role": "user", "content": "Why is the sky blue?"}
        ]
    }

    try:
        print("\n--- Testing generate (OpenAI SYNC) ---")
        response_text = client.generate(payload)
        print("Response received:\n", response_text)
    finally:
        client.close()


async def test_openai_stream():
    """Test async streaming with OpenAI."""
    client = UniversalLLMClient(
        base_url="https://api.openai.com/v1/chat/completions",
        api_key="OPENAI_API_KEY",
        model="gpt-5.2"
    )

    payload = {
        "messages": [
            {"role": "user", "content": "Write a 5-line poem about artificial intelligence."}
        ]
    }

    try:
        print("\n--- Testing stream (OpenAI ASYNC STREAM) ---")
        async for chunk in client.stream(payload):
            print(chunk, end="", flush=True)
        print("\n\nStream complete.")
    finally:
        await client.aclose()


