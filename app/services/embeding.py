import logging
import os

import httpx

logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text-v2-moe")

# nomic-embed-text-v2 est entraîné avec des préfixes de tâche :
# sans eux, la qualité de la recherche baisse nettement.
_DOC_PREFIX = "search_document: "
_QUERY_PREFIX = "search_query: "


class EmbeddingError(Exception):
    pass


class Embedding:
    """Client du modèle d'embedding servi par Ollama (POST /api/embed).

    Usage :
        async with Embedding() as embedder:
            vectors = await embedder.embed_documents([c.text for c in chunks])
            query_vector = await embedder.embed_query("Ma question ?")
    """

    def __init__(
        self,
        model: str = EMBED_MODEL,
        base_url: str = OLLAMA_URL,
        batch_size: int = 32,
        timeout: float = 120.0,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        self.model = model
        self.base_url = base_url
        self.batch_size = batch_size
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vectorise les chunks à indexer (un vecteur par texte, même ordre)."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            vectors.extend(await self._embed([_DOC_PREFIX + t for t in batch]))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        """Vectorise la question de l'utilisateur au moment de la recherche."""
        [vector] = await self._embed([_QUERY_PREFIX + text])
        return vector

    async def _embed(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []

        try:
            response = await self._client.post(
                "/api/embed",
                json={"model": self.model, "input": inputs},
            )
        except httpx.HTTPError as e:
            raise EmbeddingError(
                f"Ollama injoignable sur {self.base_url} ({e!r}). "
                "Est-ce que `ollama serve` tourne ?"
            ) from e

        if response.status_code == 404:
            raise EmbeddingError(
                f"Modèle '{self.model}' introuvable : ollama pull {self.model}"
            )
        if response.is_error:
            raise EmbeddingError(
                f"Ollama a répondu {response.status_code} : {response.text}"
            )

        embeddings = response.json()["embeddings"]
        if len(embeddings) != len(inputs):
            raise EmbeddingError(
                f"{len(inputs)} textes envoyés, {len(embeddings)} vecteurs reçus"
            )

        logger.debug("embedded %d texts with %s", len(inputs), self.model)
        return embeddings

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "Embedding":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()
