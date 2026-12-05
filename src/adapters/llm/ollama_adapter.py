"""
adapters/llm/ollama_adapter.py
--------------------------------
LLM adapter using local Ollama.
Used for structured extraction and synthetic clinical report generation.

Implements: LLMPort
"""

import os
import requests
from loguru import logger
from src.domain.ports import LLMPort


class OllamaAdapter(LLMPort):
    """
    Local Ollama adapter — no API costs, data stays on-premise.
    Privacy by design: clinical data never leaves the local network.
    """

    def __init__(
        self,
        model:    str | None = None,
        base_url: str | None = None,
        timeout:  int = 180,
    ):
        self.model    = model    or os.getenv("OLLAMA_MODEL",   "llama3.1")
        self.base_url = base_url or os.getenv("OLLAMA_URL",     "http://localhost:11434")
        self.timeout  = timeout

    def complete(
        self,
        system: str,
        prompt: str,
        temperature: float = 0.1,
        num_predict: int = 2048,
    ) -> str:
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model":   self.model,
                "messages":[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": prompt},
                ],
                "stream":  False,
                "options": {
                    "temperature": temperature,
                    "num_predict": num_predict,
                },
            },
            timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()["message"]["content"]