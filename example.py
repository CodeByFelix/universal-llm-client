import asyncio
import os
from pydantic import BaseModel
from llm_client import UniversalLLMClient
from messages import SystemMessage, HumanMessage

class CharacterStats(BaseModel):
    name: str
    class_type: str
    level: int
    health: int
    mana: int

async def test_groq_async():
    """Test standard async generation with Groq and an open-source model."""
    client = UniversalLLMClient(
        base_url="https://api.groq.com/openai/v1/chat/completions",
        api_key="GROQ_API_KEY",
        model="gpt-oss-120b",
        max_retries=2,
        default_params={
            "temperature": 0.7,
            "max_tokens": 512
        }
    )

    payload = {
        "messages": [
            SystemMessage(content="You are a senior networking engineer."),
            HumanMessage(content="Explain connection pooling in 2 sentences.")
        ]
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
            HumanMessage(content="Why is the sky blue?")
        ]
    }

    try:
        print("\n--- Testing generate (OpenAI SYNC) ---")
        response_text = client.generate(payload)
        print("Response received:\n", response_text)
    finally:
        client.close()


def test_structured_output():
    """Test structured output generation."""
    client = UniversalLLMClient(
        base_url="https://api.openai.com/v1/chat/completions",
        api_key="OPENAI_API_KEY",
        model="gpt-4o"
    )
    
    payload = {
        "messages": [
            SystemMessage(content="You are a game master generating random players."),
            HumanMessage(content="Generate a level 5 wizard character.")
        ]
    }
    
    try:
        print("\n--- Testing generate_structured (OpenAI SYNC) ---")
        character = client.generate_structured(payload, CharacterStats)
        print("Structured Response received:")
        print(f"Name: {character.name}")
        print(f"Class: {character.class_type} (Level {character.level})")
        print(f"HP/MP: {character.health}/{character.mana}")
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
            HumanMessage(content="Write a 5-line poem about artificial intelligence.")
        ]
    }

    try:
        print("\n--- Testing stream (OpenAI ASYNC STREAM) ---")
        async for chunk in client.stream(payload):
            print(chunk, end="", flush=True)
        print("\n\nStream complete.")
    finally:
        await client.aclose()
