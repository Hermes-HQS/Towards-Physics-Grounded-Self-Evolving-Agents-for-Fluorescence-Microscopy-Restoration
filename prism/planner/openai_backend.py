"""OpenAI-compatible MLLM backend for LLMPlanner (paper §3.2).

API-key slots (environment variables — never hard-code secrets):

    LLM_API_KEY    Bearer token for an OpenAI-compatible endpoint
    LLM_API_BASE   Base URL without trailing /v1
                   e.g. https://api.openai.com

Usage
-----
    export LLM_API_KEY=sk-...
    export LLM_API_BASE=https://your-endpoint.example

    from prism.planner.openai_backend import OpenAIBackend
    from prism.planner.llm_planner import LLMPlanner
    planner = LLMPlanner(OpenAIBackend(model="qwen3-vl-plus"))
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Optional

_LLM_KEY_ENV = "LLM_API_KEY"
_LLM_BASE_ENV = "LLM_API_BASE"


def _load_creds() -> tuple[str, str]:
    """Return (api_key, base_url). Raises RuntimeError if unset."""
    k = os.environ.get(_LLM_KEY_ENV, "").strip()
    if not k:
        raise RuntimeError(
            f"{_LLM_KEY_ENV} is not set. Example:\n"
            f"  export {_LLM_KEY_ENV}=sk-...\n"
            f"  export {_LLM_BASE_ENV}=https://api.openai.com"
        )
    base = os.environ.get(_LLM_BASE_ENV, "").strip().rstrip("/")
    if not base:
        raise RuntimeError(
            f"{_LLM_KEY_ENV} is set but {_LLM_BASE_ENV} is missing. "
            f"Example: export {_LLM_BASE_ENV}=https://api.openai.com"
        )
    if base.endswith("/v1"):
        base = base[:-3]
    return k, base


class OpenAIBackend:
    """Callable backend: (prompt, images=None) -> response text."""

    def __init__(
        self,
        model: str = "qwen3-vl-plus",
        max_tokens: int = 2000,
        temperature: float = 0.0,
        timeout_s: float = 120.0,
        system: Optional[str] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        if api_key and api_base:
            token, base = api_key.strip(), api_base.rstrip("/")
            if base.endswith("/v1"):
                base = base[:-3]
        else:
            token, base = _load_creds()
        self._token = token
        self._base = base
        self.model = model
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.system = system or (
            "You are a sequential fluorescence-microscopy restoration planner. "
            "Reply with EXACTLY one JSON object matching the user schema — "
            "no markdown fences, no prose outside the JSON."
        )
        self.total_calls = 0
        self.total_in = 0
        self.total_out = 0
        self.last_latency_s: float = 0.0
        self.last_raw_response: dict = {}

    def __call__(self, prompt: str, images: Optional[list] = None) -> str:
        url = self._base + "/v1/chat/completions"
        if images:
            user_content: list | str = [{"type": "text", "text": prompt}]
            for uri in images:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": uri},
                })
        else:
            user_content = prompt
        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": user_content},
            ],
        }).encode()
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {self._token}",
            },
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            self.last_latency_s = time.perf_counter() - t0
            return json.dumps({
                "metadata": {"DN": "absent", "DC": "absent", "DS": "absent"},
                "trajectory": [],
                "reason": f"http_{e.code}: {e.reason}",
            })
        except Exception as e:
            self.last_latency_s = time.perf_counter() - t0
            return json.dumps({
                "metadata": {"DN": "absent", "DC": "absent", "DS": "absent"},
                "trajectory": [],
                "reason": f"{type(e).__name__}: {str(e)[:120]}",
            })
        self.last_latency_s = time.perf_counter() - t0
        self.last_raw_response = data
        try:
            msg = data["choices"][0].get("message") or {}
            text = (msg.get("content") or "").strip()
            if not text:
                import re
                reasoning = msg.get("reasoning_content") or ""
                objs = re.findall(r"\{[^{}]*\}", reasoning)
                text = objs[-1].strip() if objs else ""
        except Exception:
            text = ""
        try:
            usage = data.get("usage") or {}
            self.total_calls += 1
            self.total_in += int(usage.get("prompt_tokens", 0))
            self.total_out += int(usage.get("completion_tokens", 0))
        except Exception:
            pass
        if not text:
            return json.dumps({
                "metadata": {"DN": "absent", "DC": "absent", "DS": "absent"},
                "trajectory": [],
                "reason": "empty_response",
            })
        return text

    def summary(self) -> str:
        return (
            f"OpenAIBackend model={self.model!r} calls={self.total_calls} "
            f"in_tok={self.total_in} out_tok={self.total_out} "
            f"latency_last={self.last_latency_s:.2f}s"
        )
