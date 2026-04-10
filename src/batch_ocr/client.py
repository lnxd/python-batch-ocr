from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import requests

from .models import OcrResult


def encode_png_base64(path: Path) -> str:
    with path.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ocr_one_page(
    *,
    endpoint: str,
    api_path: str,
    api_token: str | None,
    token_header: str,
    model: str,
    prompt: str,
    system_prompt: str | None,
    page_png: Path,
    timeout_seconds: int,
    session: requests.Session,
) -> OcrResult:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append(
        {
            "role": "user",
            "content": prompt,
            "images": [encode_png_base64(page_png)],
        }
    )

    payload = {
        "model": model,
        "stream": False,
        "messages": messages,
    }

    headers: dict[str, str] = {}
    if api_token:
        if token_header.lower() == "authorization":
            headers["Authorization"] = f"Bearer {api_token}"
        else:
            headers[token_header] = api_token

    url = endpoint.rstrip("/") + "/" + api_path.lstrip("/")
    response = session.post(url, json=payload, headers=headers, timeout=timeout_seconds)
    response.raise_for_status()
    body = response.json()

    message = body.get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Unexpected API response shape: {json.dumps(body)[:600]}")

    # Ollama /api/chat: prompt_eval_count + eval_count.
    # OpenAI-compatible responses may expose usage.prompt_tokens/completion_tokens.
    input_tokens = body.get("prompt_eval_count")
    output_tokens = body.get("eval_count")
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    if input_tokens is None:
        input_tokens = usage.get("prompt_tokens")
    if output_tokens is None:
        output_tokens = usage.get("completion_tokens")

    if not isinstance(input_tokens, int):
        input_tokens = None
    if not isinstance(output_tokens, int):
        output_tokens = None

    return OcrResult(
        content=content.strip(), input_tokens=input_tokens, output_tokens=output_tokens
    )
