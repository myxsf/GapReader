"""Minimal client for OpenAI-compatible chat endpoints (a local vLLM server or a hosted API); standard library only.

Settings are read from the environment or from a file `.env` in the working directory (never commit it):

    LLM_BASE_URL           endpoint base, e.g. http://127.0.0.1:8000 or https://api.example.com/v1
    LLM_MODEL              model name served at that endpoint
    LLM_API_KEY            bearer key, if the endpoint needs one
    LLM_NO_TEMPERATURE=1   for models that reject a temperature
    LLM_MAX_TOKENS_FIELD   max_tokens (default) or max_completion_tokens

A base ending in /v1 or /openai gets /chat/completions appended; any other base gets /v1/chat/completions.
"""

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def _load_env(path=Path(".env")):
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def endpoint(url):
    base = url.rstrip("/")
    return base + "/chat/completions" if base.endswith(("/v1", "/openai")) else base + "/v1/chat/completions"


def image_message(png_bytes, text):
    """A user message with one PNG image and a text prompt."""
    url = "data:image/png;base64," + base64.b64encode(png_bytes).decode()
    return {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}],
    }


def chat(messages, max_tokens=512, url=None, model=None, timeout=900, retries=4):
    """Content of the first choice ('' if empty), at temperature 0. Retries on rate limits, server errors and
    timeouts; raises on other errors."""
    _load_env()
    url = url or os.environ["LLM_BASE_URL"]
    model = model or os.environ["LLM_MODEL"]
    body = dict(model=model, messages=messages)
    if not os.environ.get("LLM_NO_TEMPERATURE"):
        body["temperature"] = 0
    body[os.environ.get("LLM_MAX_TOKENS_FIELD") or "max_tokens"] = max_tokens
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LLM_API_KEY"]
    err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(endpoint(url), json.dumps(body).encode(), headers)
            out = json.load(urllib.request.urlopen(req, timeout=timeout))
            return out["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            err = RuntimeError(f"HTTP {e.code}: " + e.read().decode("utf-8", "replace")[:300])
            if e.code not in (408, 409, 429, 500, 502, 503, 504):
                raise err
        except Exception as e:  # network errors and timeouts are retried
            err = e
        time.sleep(min(60, 5 * 2**attempt))
    raise err
