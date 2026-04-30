from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

class BaseMessage(BaseModel):
    """Base class for all LLM messages."""
    content: str
    role: str
    additional_kwargs: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the message to the dictionary format expected by OpenAI-style APIs."""
        message_dict = {"role": self.role, "content": self.content}
        if self.additional_kwargs:
            message_dict.update(self.additional_kwargs)
        return message_dict

class SystemMessage(BaseMessage):
    """A message providing system instructions to the LLM."""
    role: str = "system"

class HumanMessage(BaseMessage):
    """A message originating from an end user."""
    role: str = "user"

class AIMessage(BaseMessage):
    """A message originating from an LLM."""
    role: str = "assistant"
    tool_calls: Optional[List[Dict[str, Any]]] = None

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        return d

class ToolMessage(BaseMessage):
    """A message containing the results of a tool execution."""
    role: str = "tool"
    tool_call_id: str

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["tool_call_id"] = self.tool_call_id
        return d

def format_messages(messages: List[Any]) -> List[dict[str, Any]]:
    """
    Format a list of message objects or dictionaries into the raw dictionary 
    format required by OpenAI-compatible endpoints.
    """
    formatted = []
    for msg in messages:
        if isinstance(msg, dict):
            formatted.append(msg)
        elif isinstance(msg, BaseMessage):
            formatted.append(msg.to_dict())
        else:
            raise ValueError(f"Unsupported message type: {type(msg)}")
    return formatted
