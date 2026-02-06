# Copyright © 2024 Apple Inc.

import json
import unittest

from mlx_lm.anthropic_compat import (
    content_block_delta_event,
    content_block_start_event,
    content_block_stop_event,
    convert_anthropic_request,
    convert_anthropic_tools,
    format_anthropic_error,
    format_anthropic_response,
    format_sse_event,
    map_stop_reason,
    message_delta_event,
    message_start_event,
    message_stop_event,
    ping_event,
)


class TestConvertAnthropicRequest(unittest.TestCase):
    def test_simple_string_messages(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": "Hello"},
            ],
        }
        messages, tools = convert_anthropic_request(body)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[0]["content"], "Hello")
        self.assertIsNone(tools)

    def test_system_as_string(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "system": "You are a helpful assistant.",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        messages, tools = convert_anthropic_request(body)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], "You are a helpful assistant.")
        self.assertEqual(messages[1]["role"], "user")

    def test_system_as_content_blocks(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "system": [
                {"type": "text", "text": "You are "},
                {"type": "text", "text": "helpful."},
            ],
            "messages": [{"role": "user", "content": "Hello"}],
        }
        messages, _ = convert_anthropic_request(body)
        self.assertEqual(messages[0]["content"], "You are helpful.")

    def test_content_blocks_text(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello world"}],
                }
            ],
        }
        messages, _ = convert_anthropic_request(body)
        self.assertEqual(messages[0]["content"], "Hello world")

    def test_tool_use_in_assistant_message(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_use",
                            "id": "toolu_123",
                            "name": "get_weather",
                            "input": {"city": "SF"},
                        },
                    ],
                }
            ],
        }
        messages, _ = convert_anthropic_request(body)
        self.assertEqual(len(messages), 1)
        msg = messages[0]
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(msg["content"], "Let me check.")
        self.assertEqual(len(msg["tool_calls"]), 1)
        tc = msg["tool_calls"][0]
        self.assertEqual(tc["id"], "toolu_123")
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"city": "SF"})

    def test_tool_result_conversion(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_123",
                            "content": "72°F and sunny",
                        }
                    ],
                }
            ],
        }
        messages, _ = convert_anthropic_request(body)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "tool")
        self.assertEqual(messages[0]["tool_call_id"], "toolu_123")
        self.assertEqual(messages[0]["content"], "72°F and sunny")

    def test_tool_result_with_content_blocks(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_456",
                            "content": [
                                {"type": "text", "text": "Result: "},
                                {"type": "text", "text": "success"},
                            ],
                        }
                    ],
                }
            ],
        }
        messages, _ = convert_anthropic_request(body)
        self.assertEqual(messages[0]["content"], "Result: success")

    def test_tools_conversion(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get weather info",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
        }
        _, tools = convert_anthropic_request(body)
        self.assertIsNotNone(tools)
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["function"]["name"], "get_weather")
        self.assertEqual(tools[0]["function"]["description"], "Get weather info")

    def test_thinking_blocks_skipped(self):
        body = {
            "model": "test-model",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Let me think..."},
                        {"type": "text", "text": "The answer is 42."},
                    ],
                }
            ],
        }
        messages, _ = convert_anthropic_request(body)
        self.assertEqual(messages[0]["content"], "The answer is 42.")


class TestConvertAnthropicTools(unittest.TestCase):
    def test_basic_tool_conversion(self):
        tools = [
            {
                "name": "calculator",
                "description": "Perform math",
                "input_schema": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                },
            }
        ]
        result = convert_anthropic_tools(tools)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["type"], "function")
        func = result[0]["function"]
        self.assertEqual(func["name"], "calculator")
        self.assertEqual(func["description"], "Perform math")
        self.assertIn("properties", func["parameters"])

    def test_tool_without_description(self):
        tools = [{"name": "noop", "input_schema": {"type": "object"}}]
        result = convert_anthropic_tools(tools)
        self.assertEqual(result[0]["function"]["description"], "")


class TestMapStopReason(unittest.TestCase):
    def test_stop_to_end_turn(self):
        self.assertEqual(map_stop_reason("stop"), "end_turn")

    def test_length_to_max_tokens(self):
        self.assertEqual(map_stop_reason("length"), "max_tokens")

    def test_tool_calls_to_tool_use(self):
        self.assertEqual(map_stop_reason("tool_calls"), "tool_use")

    def test_none_to_end_turn(self):
        self.assertEqual(map_stop_reason(None), "end_turn")

    def test_unknown_to_end_turn(self):
        self.assertEqual(map_stop_reason("unknown"), "end_turn")


class TestFormatAnthropicResponse(unittest.TestCase):
    def test_basic_text_response(self):
        resp = format_anthropic_response(
            text="Hello!",
            finish_reason="stop",
            prompt_token_count=10,
            completion_token_count=5,
            model="test-model",
            request_id="msg_123",
        )
        self.assertEqual(resp["id"], "msg_123")
        self.assertEqual(resp["type"], "message")
        self.assertEqual(resp["role"], "assistant")
        self.assertEqual(resp["model"], "test-model")
        self.assertEqual(resp["stop_reason"], "end_turn")
        self.assertIsNone(resp["stop_sequence"])
        self.assertEqual(len(resp["content"]), 1)
        self.assertEqual(resp["content"][0]["type"], "text")
        self.assertEqual(resp["content"][0]["text"], "Hello!")
        self.assertEqual(resp["usage"]["input_tokens"], 10)
        self.assertEqual(resp["usage"]["output_tokens"], 5)

    def test_response_with_thinking(self):
        resp = format_anthropic_response(
            text="42",
            finish_reason="stop",
            prompt_token_count=10,
            completion_token_count=20,
            model="test-model",
            request_id="msg_456",
            reasoning_text="Let me think about this...",
        )
        self.assertEqual(len(resp["content"]), 2)
        self.assertEqual(resp["content"][0]["type"], "thinking")
        self.assertEqual(resp["content"][0]["thinking"], "Let me think about this...")
        self.assertEqual(resp["content"][1]["type"], "text")

    def test_response_with_tool_calls(self):
        tool_calls = [
            {
                "id": "toolu_abc",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "Tokyo"}',
                },
            }
        ]
        resp = format_anthropic_response(
            text="",
            finish_reason="tool_calls",
            prompt_token_count=10,
            completion_token_count=15,
            model="test-model",
            request_id="msg_789",
            tool_calls=tool_calls,
        )
        self.assertEqual(resp["stop_reason"], "tool_use")
        # Should have tool_use block (no text since text is empty)
        tool_block = [c for c in resp["content"] if c["type"] == "tool_use"]
        self.assertEqual(len(tool_block), 1)
        self.assertEqual(tool_block[0]["name"], "get_weather")
        self.assertEqual(tool_block[0]["input"], {"city": "Tokyo"})
        self.assertEqual(tool_block[0]["id"], "toolu_abc")

    def test_empty_response(self):
        resp = format_anthropic_response(
            text="",
            finish_reason="length",
            prompt_token_count=10,
            completion_token_count=0,
            model="test-model",
            request_id="msg_empty",
        )
        self.assertEqual(resp["stop_reason"], "max_tokens")
        self.assertEqual(len(resp["content"]), 1)
        self.assertEqual(resp["content"][0]["type"], "text")
        self.assertEqual(resp["content"][0]["text"], "")


class TestFormatAnthropicError(unittest.TestCase):
    def test_error_format(self):
        err = format_anthropic_error("invalid_request_error", "max_tokens is required")
        self.assertEqual(err["type"], "error")
        self.assertEqual(err["error"]["type"], "invalid_request_error")
        self.assertEqual(err["error"]["message"], "max_tokens is required")


class TestSSEEventFormatters(unittest.TestCase):
    def _parse_sse(self, data: bytes):
        """Parse SSE bytes into (event_type, json_data)."""
        text = data.decode()
        lines = text.strip().split("\n")
        event_type = None
        json_data = None
        for line in lines:
            if line.startswith("event: "):
                event_type = line[7:]
            elif line.startswith("data: "):
                json_data = json.loads(line[6:])
        return event_type, json_data

    def test_format_sse_event(self):
        result = format_sse_event("test_event", {"type": "test"})
        event_type, data = self._parse_sse(result)
        self.assertEqual(event_type, "test_event")
        self.assertEqual(data["type"], "test")

    def test_message_start_event(self):
        result = message_start_event("test-model", "msg_123", 25)
        event_type, data = self._parse_sse(result)
        self.assertEqual(event_type, "message_start")
        self.assertEqual(data["type"], "message_start")
        msg = data["message"]
        self.assertEqual(msg["id"], "msg_123")
        self.assertEqual(msg["model"], "test-model")
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(msg["content"], [])
        self.assertEqual(msg["usage"]["input_tokens"], 25)

    def test_content_block_start_text(self):
        result = content_block_start_event(0, "text")
        event_type, data = self._parse_sse(result)
        self.assertEqual(event_type, "content_block_start")
        self.assertEqual(data["index"], 0)
        self.assertEqual(data["content_block"]["type"], "text")
        self.assertEqual(data["content_block"]["text"], "")

    def test_content_block_start_tool_use(self):
        result = content_block_start_event(
            1, "tool_use", id="toolu_123", name="get_weather"
        )
        _, data = self._parse_sse(result)
        self.assertEqual(data["content_block"]["type"], "tool_use")
        self.assertEqual(data["content_block"]["id"], "toolu_123")
        self.assertEqual(data["content_block"]["name"], "get_weather")

    def test_content_block_delta_text(self):
        result = content_block_delta_event(0, "text_delta", "Hello")
        event_type, data = self._parse_sse(result)
        self.assertEqual(event_type, "content_block_delta")
        self.assertEqual(data["index"], 0)
        self.assertEqual(data["delta"]["type"], "text_delta")
        self.assertEqual(data["delta"]["text"], "Hello")

    def test_content_block_delta_thinking(self):
        result = content_block_delta_event(0, "thinking_delta", "Let me think...")
        _, data = self._parse_sse(result)
        self.assertEqual(data["delta"]["type"], "thinking_delta")
        self.assertEqual(data["delta"]["thinking"], "Let me think...")

    def test_content_block_delta_json(self):
        result = content_block_delta_event(1, "input_json_delta", '{"city": "SF"}')
        _, data = self._parse_sse(result)
        self.assertEqual(data["delta"]["type"], "input_json_delta")
        self.assertEqual(data["delta"]["partial_json"], '{"city": "SF"}')

    def test_content_block_stop(self):
        result = content_block_stop_event(0)
        event_type, data = self._parse_sse(result)
        self.assertEqual(event_type, "content_block_stop")
        self.assertEqual(data["index"], 0)

    def test_message_delta(self):
        result = message_delta_event("end_turn", 42)
        event_type, data = self._parse_sse(result)
        self.assertEqual(event_type, "message_delta")
        self.assertEqual(data["delta"]["stop_reason"], "end_turn")
        self.assertEqual(data["usage"]["output_tokens"], 42)

    def test_message_stop(self):
        result = message_stop_event()
        event_type, data = self._parse_sse(result)
        self.assertEqual(event_type, "message_stop")

    def test_ping(self):
        result = ping_event()
        event_type, data = self._parse_sse(result)
        self.assertEqual(event_type, "ping")
        self.assertEqual(data["type"], "ping")


if __name__ == "__main__":
    unittest.main()
