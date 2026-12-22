# Send chat requests to OpenAI and parse JSON replies wrapped in Markdown fences.

import json
import re
from typing import Iterable

import openai
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from openai.types.chat.completion_create_params import CompletionCreateParamsNonStreaming, ResponseFormat


def call_openai_api(
    messages: Iterable[ChatCompletionMessageParam],
    model: str,
    api_key: str,
    response_format: ResponseFormat | None = None,
    temperature: float | None = None,
    base_url: str | None = None,
) -> ChatCompletion:
    """
    Call the OpenAI API with the given messages.
    """
    client = openai.OpenAI(api_key=api_key, base_url=base_url or None)
    kwargs: CompletionCreateParamsNonStreaming = {
        "model": model,
        "messages": messages,
        "reasoning_effort": "low",
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    if temperature is not None:
        kwargs["temperature"] = temperature

    return client.chat.completions.create(**kwargs)


def parse_markdown_json(s: str):
    """
    Parse JSON that might be wrapped in markdown code blocks.
    """
    cleaned = s.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    return json.loads(cleaned)
