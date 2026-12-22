# Run persona prompts through OpenAI or Ollama and collect responses in a common format.

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from openai.types.chat import ChatCompletionMessageParam

from .api import call_openai_api


class GenerationBackend:
    def __init__(self, backend_id: str, config: Dict[str, Any]):
        self.backend_id = backend_id
        self.config = config

    def generate(self, messages: List[ChatCompletionMessageParam]) -> Dict[str, Any]:
        raise NotImplementedError


class OpenAIBackend(GenerationBackend):
    def generate(self, messages: List[ChatCompletionMessageParam]) -> Dict[str, Any]:
        api_key_env = self.config.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"{api_key_env} is not set")

        started = time.time()
        resp = call_openai_api(
            messages=messages,
            model=self.config["model"],
            api_key=api_key,
            response_format={"type": "json_object"},
            temperature=self.config.get("temperature"),
            base_url=self.config.get("base_url"),
        )
        latency_seconds = time.time() - started

        return {
            "response_text": resp.choices[0].message.content,
            "response_raw": serialize_openai_response(resp),
            "response_model": getattr(resp, "model", None),
            "latency_seconds": latency_seconds,
        }


class OllamaBackend(GenerationBackend):
    def generate(self, messages: List[ChatCompletionMessageParam]) -> Dict[str, Any]:
        base_url = self.config.get("base_url", "http://localhost:11434").rstrip("/")
        payload: Dict[str, Any] = {
            "model": self.config["model"],
            "messages": messages,
            "stream": False,
            "format": "json",
        }
        options = {}
        if self.config.get("temperature") is not None:
            options["temperature"] = self.config["temperature"]
        if options:
            payload["options"] = options

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        timeout = float(self.config.get("timeout_seconds", 300))
        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        latency_seconds = time.time() - started

        message = raw.get("message") if isinstance(raw, dict) else None
        response_text = message.get("content") if isinstance(message, dict) else raw.get("response")

        return {
            "response_text": response_text,
            "response_raw": raw,
            "response_model": raw.get("model") if isinstance(raw, dict) else None,
            "latency_seconds": latency_seconds,
        }


def build_backend(backend_id: str, config: Dict[str, Any]) -> GenerationBackend:
    backend_type = config.get("type")
    if backend_type == "openai":
        return OpenAIBackend(backend_id, config)
    if backend_type == "ollama":
        return OllamaBackend(backend_id, config)
    raise ValueError(f"Unsupported backend type for {backend_id}: {backend_type}")


def serialize_openai_response(resp) -> dict:
    choices_serializable = []
    for c in resp.choices:
        choices_serializable.append(
            {
                "index": c.index,
                "finish_reason": getattr(c, "finish_reason", None),
                "message": {
                    "role": c.message.role,
                    "content": c.message.content,
                },
            }
        )

    usage_serializable = None
    if hasattr(resp, "usage") and resp.usage is not None:
        usage_serializable = {
            k: int(v)
            for k, v in resp.usage.__dict__.items()
            if isinstance(v, (int, float))
        }

    return {
        "id": getattr(resp, "id", None),
        "created": getattr(resp, "created", None),
        "model": getattr(resp, "model", None),
        "usage": usage_serializable,
        "choices": choices_serializable,
    }
