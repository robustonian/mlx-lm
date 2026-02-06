# Copyright © 2024 Apple Inc.

"""
Anthropic Messages API compatibility layer.

Provides conversion functions between the Anthropic Messages API format
and the internal (OpenAI-compatible) format used by the mlx-lm server.
"""

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple


def convert_anthropic_request(body: dict) -> Tuple[List[dict], Optional[List[dict]]]:
    """
    Convert an Anthropic Messages API request body into internal message format.

    Returns:
        Tuple of (messages, tools) in OpenAI-compatible format.
    """
    messages = []

    # Handle system prompt (top-level parameter in Anthropic API)
    system = body.get("system")
    if system:
        if isinstance(system, str):
            messages.append({"role": "system", "content": system})
        elif isinstance(system, list):
            # Array of content blocks
            text = "".join(
                block["text"] for block in system if block.get("type") == "text"
            )
            messages.append({"role": "system", "content": text})

    # Convert messages
    for msg in body.get("messages", []):
        converted = _convert_message(msg)
        if isinstance(converted, list):
            messages.extend(converted)
        else:
            messages.append(converted)

    # Convert tools
    tools = None
    if body.get("tools"):
        tools = convert_anthropic_tools(body["tools"])

    return messages, tools


def _convert_message(msg: dict) -> Any:
    """Convert a single Anthropic message to OpenAI format."""
    role = msg["role"]
    content = msg.get("content", "")

    # Simple string content
    if isinstance(content, str):
        return {"role": role, "content": content}

    # Content blocks array
    if not isinstance(content, list):
        return {"role": role, "content": content}

    text_parts = []
    tool_calls = []
    tool_results = []

    for block in content:
        block_type = block.get("type", "text")

        if block_type == "text":
            text_parts.append(block.get("text", ""))

        elif block_type == "tool_use":
            # Assistant's tool use -> OpenAI tool_calls format
            tool_calls.append(
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": json.dumps(
                            block["input"], ensure_ascii=False
                        ),
                    },
                }
            )

        elif block_type == "tool_result":
            # User's tool result -> OpenAI tool message
            result_content = block.get("content", "")
            if isinstance(result_content, list):
                result_content = "".join(
                    b.get("text", "") for b in result_content if b.get("type") == "text"
                )
            tool_results.append(
                {
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": str(result_content),
                }
            )

        elif block_type == "thinking":
            # Thinking blocks in input are informational; skip them
            pass

    # Build result message(s)
    if tool_results:
        # tool_result blocks come in user messages; return as separate tool messages
        result = []
        if text_parts:
            result.append({"role": role, "content": "".join(text_parts)})
        result.extend(tool_results)
        return result

    if tool_calls:
        # Assistant message with tool calls
        return {
            "role": "assistant",
            "content": "".join(text_parts) if text_parts else None,
            "tool_calls": tool_calls,
        }

    # Regular text message
    return {"role": role, "content": "".join(text_parts)}


def convert_anthropic_tools(tools: List[dict]) -> List[dict]:
    """
    Convert Anthropic tool definitions to OpenAI format.

    Anthropic: {"name": "...", "description": "...", "input_schema": {...}}
    OpenAI:    {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    result = []
    for tool in tools:
        result.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {}),
                },
            }
        )
    return result


def map_stop_reason(internal_reason: Optional[str]) -> str:
    """Map internal stop reason to Anthropic stop_reason."""
    mapping = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
    }
    if internal_reason is None:
        return "end_turn"
    return mapping.get(internal_reason, "end_turn")


def format_anthropic_response(
    text: str,
    finish_reason: Optional[str],
    prompt_token_count: int,
    completion_token_count: int,
    model: str,
    request_id: str,
    tool_calls: Optional[List[dict]] = None,
    reasoning_text: Optional[str] = None,
) -> dict:
    """Format a complete (non-streaming) Anthropic Messages API response."""
    content = []

    # Add thinking block if present
    if reasoning_text:
        content.append({"type": "thinking", "thinking": reasoning_text})

    # Add text block
    if text:
        content.append({"type": "text", "text": text})

    # Add tool_use blocks
    if tool_calls:
        for tc in tool_calls:
            func = tc.get("function", {})
            arguments = func.get("arguments", "{}")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            content.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:24]}"),
                    "name": func.get("name", ""),
                    "input": arguments,
                }
            )

    # Ensure at least one content block
    if not content:
        content.append({"type": "text", "text": ""})

    return {
        "id": request_id,
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": model,
        "stop_reason": map_stop_reason(finish_reason),
        "stop_sequence": None,
        "usage": {
            "input_tokens": prompt_token_count,
            "output_tokens": completion_token_count,
        },
    }


def format_anthropic_error(error_type: str, message: str) -> dict:
    """
    Format an Anthropic API error response.

    error_type: "invalid_request_error", "authentication_error",
                "not_found_error", "api_error", etc.
    """
    return {
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        },
    }


# --- Streaming SSE event formatters ---


def format_sse_event(event_type: str, data: dict) -> bytes:
    """Format a named SSE event as bytes."""
    json_data = json.dumps(data, ensure_ascii=False)
    return f"event: {event_type}\ndata: {json_data}\n\n".encode()


def message_start_event(
    model: str, request_id: str, input_tokens: int
) -> bytes:
    """Format a message_start SSE event."""
    return format_sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": request_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": 0,
                },
            },
        },
    )


def ping_event() -> bytes:
    """Format a ping SSE event (keepalive)."""
    return format_sse_event("ping", {"type": "ping"})


def content_block_start_event(
    index: int,
    block_type: str,
    **kwargs,
) -> bytes:
    """
    Format a content_block_start SSE event.

    block_type: "text", "thinking", or "tool_use"
    kwargs for tool_use: id, name
    """
    content_block = {"type": block_type}
    if block_type == "text":
        content_block["text"] = ""
    elif block_type == "thinking":
        content_block["thinking"] = ""
    elif block_type == "tool_use":
        content_block["id"] = kwargs.get("id", f"toolu_{uuid.uuid4().hex[:24]}")
        content_block["name"] = kwargs.get("name", "")
        content_block["input"] = {}

    return format_sse_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": index,
            "content_block": content_block,
        },
    )


def content_block_delta_event(
    index: int,
    delta_type: str,
    content: str,
) -> bytes:
    """
    Format a content_block_delta SSE event.

    delta_type: "text_delta", "thinking_delta", or "input_json_delta"
    """
    delta = {"type": delta_type}
    if delta_type == "text_delta":
        delta["text"] = content
    elif delta_type == "thinking_delta":
        delta["thinking"] = content
    elif delta_type == "input_json_delta":
        delta["partial_json"] = content

    return format_sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": delta,
        },
    )


def content_block_stop_event(index: int) -> bytes:
    """Format a content_block_stop SSE event."""
    return format_sse_event(
        "content_block_stop",
        {
            "type": "content_block_stop",
            "index": index,
        },
    )


def message_delta_event(
    stop_reason: str,
    output_tokens: int,
    stop_sequence: Optional[str] = None,
) -> bytes:
    """Format a message_delta SSE event."""
    return format_sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": stop_sequence,
            },
            "usage": {
                "output_tokens": output_tokens,
            },
        },
    )


def message_stop_event() -> bytes:
    """Format a message_stop SSE event."""
    return format_sse_event(
        "message_stop",
        {"type": "message_stop"},
    )
