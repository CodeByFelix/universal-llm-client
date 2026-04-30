import httpx
import json
import asyncio
import time
from typing import Dict, Any, AsyncGenerator, Optional, Type, TypeVar
from pydantic import BaseModel
from messages import BaseMessage, format_messages

T = TypeVar('T', bound=BaseModel)


class LLMClientError(Exception):
    """Base exception for LLM Client errors."""
    pass

class LLMAuthError(LLMClientError):
    """Authentication failed (401/403)."""
    pass

class LLMRateLimitError(LLMClientError):
    """Rate limit exceeded (429)."""
    pass

class LLMServerError(LLMClientError):
    """Server error (5xx)."""
    pass

class LLMTimeoutError(LLMClientError):
    """Request timed out."""
    pass

class LLMConnectionError(LLMClientError):
    """Network/Connection error."""
    pass


class UniversalLLMClient:
    """
    Provider-agnostic LLM HTTP client configured for OpenAI-compatible REST endpoints.
    Maintains active connections (Connection Pooling) for maximum performance.
    """

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        default_params: Optional[Dict[str, Any]] = None,
        timeout: int = 120,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        auth_header: str = "Authorization",
        auth_prefix: str = "Bearer"
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.default_params = default_params or {}
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.auth_header = auth_header
        self.auth_prefix = auth_prefix
        
        # Connection pools for sync and async requests
        self._sync_client = httpx.Client(timeout=self.timeout)
        self._async_client = httpx.AsyncClient(timeout=self.timeout)

    def close(self):
        """Close the synchronous connection pool."""
        self._sync_client.close()

    async def aclose(self):
        """Close the asynchronous connection pool."""
        await self._async_client.aclose()

    # --------------------------
    # Internal Helpers
    # --------------------------

    def _build_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers[self.auth_header] = f"{self.auth_prefix} {self.api_key}"
        return headers

    def _build_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        final_payload = self.default_params | payload
        if self.model:
            final_payload["model"] = self.model

        if "messages" in final_payload:
            final_payload["messages"] = format_messages(final_payload["messages"])

        return final_payload

    def _map_exception(self, e: Exception) -> Exception:
        if isinstance(e, httpx.HTTPStatusError):
            status = e.response.status_code
            if status in (401, 403):
                return LLMAuthError(f"Authentication failed: {e}")
            elif status == 429:
                return LLMRateLimitError(f"Rate limit exceeded: {e}")
            elif status >= 500:
                return LLMServerError(f"Server error {status}: {e}")
            return LLMClientError(f"HTTP error {status}: {e}")
        elif isinstance(e, httpx.TimeoutException):
            return LLMTimeoutError(f"Request timed out: {e}")
        elif isinstance(e, httpx.RequestError):
            return LLMConnectionError(f"Connection error: {e}")
        return LLMClientError(f"Unknown error: {e}")

    def _should_retry(self, e: Exception) -> bool:
        if isinstance(e, httpx.HTTPStatusError):
            return e.response.status_code == 429 or e.response.status_code >= 500
        if isinstance(e, (httpx.TimeoutException, httpx.RequestError)):
            return True
        return False

    # --------------------------
    # Sync Generation
    # --------------------------

    def generate(self, payload: Dict[str, Any]) -> str:
        attempt = 0
        while True:
            try:
                response = self._sync_client.post(
                    self.base_url,
                    headers=self._build_headers(),
                    json=self._build_payload(payload)
                )
                response.raise_for_status()
                res = response.json()
                return res['choices'][0]['message']['content']
            except Exception as e:
                if attempt < self.max_retries and self._should_retry(e):
                    attempt += 1
                    time.sleep(self.retry_delay * (2 ** (attempt - 1)))
                    continue
                raise self._map_exception(e)

    # --------------------------
    # Async Generation
    # --------------------------

    async def agenerate(self, payload: Dict[str, Any]) -> str:
        attempt = 0
        while True:
            try:
                response = await self._async_client.post(
                    self.base_url,
                    headers=self._build_headers(),
                    json=self._build_payload(payload)
                )
                response.raise_for_status()
                res = response.json()
                return res['choices'][0]['message']['content']
            except Exception as e:
                if attempt < self.max_retries and self._should_retry(e):
                    attempt += 1
                    await asyncio.sleep(self.retry_delay * (2 ** (attempt - 1)))
                    continue
                raise self._map_exception(e)

    # --------------------------
    # Structured Generation
    # --------------------------

    def generate_structured(self, payload: Dict[str, Any], response_model: Type[T]) -> T:
        """
        Generates a structured Pydantic object instead of a raw string.
        """
        schema = response_model.model_json_schema()
        structured_payload = payload.copy()
        
        if "response_format" not in structured_payload:
            structured_payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.get("title", "StructuredResponse").replace(" ", "_"),
                    "schema": schema,
                    "strict": False
                }
            }
            
        response_text = self.generate(structured_payload)
        return response_model.model_validate_json(response_text)

    async def agenerate_structured(self, payload: Dict[str, Any], response_model: Type[T]) -> T:
        """
        Asynchronously generates a structured Pydantic object instead of a raw string.
        """
        schema = response_model.model_json_schema()
        structured_payload = payload.copy()
        
        if "response_format" not in structured_payload:
            structured_payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.get("title", "StructuredResponse").replace(" ", "_"),
                    "schema": schema,
                    "strict": False
                }
            }
            
        response_text = await self.agenerate(structured_payload)
        return response_model.model_validate_json(response_text)

    # --------------------------
    # Streaming (Async Only)
    # --------------------------

    async def stream(
        self,
        payload: Dict[str, Any],
        sse: bool = True
    ) -> AsyncGenerator[str, None]:
        """
        Streams tokens from provider.
        sse=True -> handles Server Sent Events format
        sse=False -> yields raw chunked lines
        """

        stream_payload = self._build_payload(payload)
        stream_payload["stream"] = True

        try:
            # We explicitly set timeout=None for streaming requests here 
            # to handle long token generations without dropping out.
            async with self._async_client.stream(
                "POST",
                self.base_url,
                headers=self._build_headers(),
                json=stream_payload,
                timeout=None
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line:
                        continue

                    if sse:
                        if line.startswith("data:"):
                            line = line.replace("data:", "").strip()

                        if line == "[DONE]":
                            break
                    try:
                        chunk = json.loads(line)
                        yield chunk['choices'][0]['delta'].get('content', '')
                    except json.JSONDecodeError:
                        # Skip malformed json blocks safely
                        continue
        except Exception as e:
            raise self._map_exception(e)
