import logging
import os

import httpx

logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")


class LLMError(Exception):
    pass


class LLM:
    """Client du modèle de génération servi par Ollama (POST /api/chat).

    Usage :
        async with LLM() as llm:
            answer = await llm.chat(system="...", user="...")
    """

    def __init__(
        self,
        model: str = LLM_MODEL,
        base_url: str = OLLAMA_URL,
        temperature: float = 0.1,
        num_ctx: int = 8192,
        timeout: float = 300.0,
    ):
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        # Ollama tronque silencieusement le prompt au-delà de num_ctx tokens :
        # 8192 laisse la place à ~5 chunks + la question + la réponse.
        self.num_ctx = num_ctx
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def chat(self, system: str, user: str) -> str:
        try:
            response = await self._client.post(
                "/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    # qwen3 "réfléchit" par défaut : beaucoup plus lent, inutile ici
                    "think": False,
                    "options": {
                        # bas = réponses fidèles au contexte plutôt que créatives
                        "temperature": self.temperature,
                        "num_ctx": self.num_ctx,
                    },
                },
            )
        except httpx.HTTPError as e:
            raise LLMError(
                f"Ollama injoignable sur {self.base_url} ({e!r}). "
                "Est-ce que `ollama serve` tourne ?"
            ) from e

        if response.status_code == 404:
            raise LLMError(
                f"Modèle '{self.model}' introuvable : ollama pull {self.model}"
            )
        if response.is_error:
            raise LLMError(
                f"Ollama a répondu {response.status_code} : {response.text}"
            )

        data = response.json()
        logger.info(
            "generated with %s: %s prompt tokens, %s output tokens, %.1fs",
            self.model,
            data.get("prompt_eval_count"),
            data.get("eval_count"),
            data.get("total_duration", 0) / 1e9,
        )
        return data["message"]["content"].strip()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "LLM":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()
