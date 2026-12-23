"""Minimal client with tools for any server that speaks the OpenAI chat format: Ollama, llama.cpp, Groq and others."""

from __future__ import annotations

import json
import os
import urllib.request


class LLM:
    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float = 300):
        self.model = model or os.environ.get("DURABLE_AGENT_LLM", "qwen2.5:7b")
        self.base_url = (base_url or os.environ.get("DURABLE_AGENT_LLM_URL", "http://localhost:11434/v1")).rstrip("/")
        self.timeout = timeout

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages, "tools": tools, "temperature": 0, "max_tokens": 600}
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("DURABLE_AGENT_LLM_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(f"{self.base_url}/chat/completions", json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            reply = json.load(response)["choices"][0]["message"]
        kept = {k: reply[k] for k in ("content", "tool_calls") if reply.get(k)}
        return {"role": "assistant", "content": "", **kept}
