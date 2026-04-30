# Universal LLM Client

A lightweight, powerful, and provider-agnostic HTTP client for Large Language Models (LLMs). Connects to any AI provider that exposes a standard OpenAI-compatible REST endpoint (e.g., OpenAI, Groq, vLLM, Together AI, local Ollama).

## Features

- **Universal Compatibility**: Works with any provider using the standard OpenAI JSON schema. Just swap the `base_url` and `api_key`.
- **Sync & Async**: First-class support for both synchronous (`generate`) and asynchronous (`agenerate`) inference.
- **Structured Output**: Native support for Pydantic models to generate structured JSON schemas seamlessly (`generate_structured`, `agenerate_structured`).
- **Message Abstraction**: Easy to use `SystemMessage` and `HumanMessage` classes for cleaner prompt definition.
- **Token Streaming**: Built-in async Server-Sent Events (SSE) stream processing for fast time-to-first-token.
- **Connection Pooling**: Eliminates HTTPS handshakes on consecutive generations using reusable `httpx` client pools, maximizing throughput and reducing latency.
- **Resiliency**: Built-in exponential backoff for rate limits, custom error exception mapping, and safe partial JSON block parsing during streams.
- **Minimal Dependencies**: Requires only `httpx` for networking and `pydantic` for structured schema validation.

## Quickstart

### 1. Synchronous Generation

```python
from llm_client import UniversalLLMClient
from messages import HumanMessage

client = UniversalLLMClient(
    base_url="https://api.openai.com/v1/chat/completions",
    api_key="your-openai-api-key",
    model="gpt-5.2",
    default_params={
        "temperature": 0.7
    }
)

payload = {
    "messages": [
        HumanMessage(content="Why is the sky blue?")
    ]
}

response = client.generate(payload)
print(response)

# Best practice to clean up connection pools when closing your app
client.close()
```

### 2. Structured Output (Sync / Async)

```python
from pydantic import BaseModel
from llm_client import UniversalLLMClient
from messages import SystemMessage, HumanMessage

class CharacterStats(BaseModel):
    name: str
    class_type: str
    level: int

client = UniversalLLMClient(
    base_url="https://api.openai.com/v1/chat/completions",
    api_key="your-openai-api-key",
    model="gpt-4o"
)

payload = {
    "messages": [
        SystemMessage(content="You are a game master."),
        HumanMessage(content="Generate a level 5 wizard character.")
    ]
}

# Generate a Pydantic object
character = client.generate_structured(payload, CharacterStats)
print(f"{character.name} the {character.class_type} (Level {character.level})")

client.close()
```

### 3. Async Streaming

```python
import asyncio
from llm_client import UniversalLLMClient
from messages import HumanMessage

async def generate_stream():
    client = UniversalLLMClient(
        base_url="https://api.groq.com/openai/v1/chat/completions",
        api_key="your-groq-api-key",
        model="gpt-oss-120b",
        max_retries=3
    )

    payload = {
        "messages": [
            HumanMessage(content="Write a short poem about AI.")
        ]
    }

    # Stream the outputs directly to your terminal or frontend
    async for chunk in client.stream(payload):
        print(chunk, end="", flush=True)

    # Clean up async connection pools
    await client.aclose()

asyncio.run(generate_stream())
```

## Error Handling

The client maps standard HTTP status exceptions to explicit custom errors inside `llm_client.py` so you can gracefully handle upstream issues without parsing tracebacks:
* `LLMRateLimitError`: For 429 status codes (automatically handled sequentially by max_retries).
* `LLMAuthError`: For invalid API keys.
* `LLMTimeoutError`: For models that take too long to start generating.
