from __future__ import annotations

import json
import re
from typing import Any

import httpx

from jarvis.config.models import AppConfig


class LLMClientError(RuntimeError):
    """Raised when the remote LLM returns an invalid or unusable response."""


class OpenAICompatibleClient:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        text = self.complete_text(
            system_prompt,
            user_prompt,
            json_mode=self.config.json_mode,
        )
        return self._extract_json(text)

    def complete_text(self, system_prompt: str, user_prompt: str, *, json_mode: bool = False) -> str:
        if not self.config.api_key:
            raise LLMClientError("Missing API key. Set api_key in config.toml or JARVIS_API_KEY.")

        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        url = self.config.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=self.config.timeout)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMClientError(f"LLM request failed: {exc}") from exc

        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"Unexpected LLM payload: {data!r}") from exc

        return self._content_to_text(content)

    def _content_to_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    chunks.append(str(item.get("text", "")))
                else:
                    chunks.append(str(item))
            return "\n".join(chunks)
        raise LLMClientError(f"Unsupported message content type: {type(content)!r}")

    def _extract_json(self, text: str) -> dict[str, Any]:
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
            stripped = re.sub(r"\s*```$", "", stripped)

        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            start = stripped.find("{")
            end = stripped.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise LLMClientError(f"Model did not return valid JSON: {text}")
            try:
                return json.loads(stripped[start : end + 1])
            except json.JSONDecodeError as exc:
                raise LLMClientError(f"Model returned malformed JSON: {text}") from exc
