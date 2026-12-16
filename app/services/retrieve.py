from chromadb.api.types import PyEmbedding, Where
from pydantic import BaseModel

from app.constants import EXCERPT_CHARS
from app.services.db import chroma_collection


class Source(BaseModel):
    ref: int                # le numéro [n] cité dans la réponse
    doc_id: str
    source: str             # nom du fichier
    page: int
    chunk_index: int
    distance: float         # plus petit = plus proche de la question
    excerpt: str


def retrieve(
    query_vector: list[float], top_k: int, doc_id: str | None
) -> list[tuple[Source, str]]:
    """Les top_k chunks les plus proches de la question.

    Renvoie (source pour la réponse, texte complet pour le prompt).

    Synchrone (client Chroma bloquant) : à appeler via asyncio.to_thread().
    """
    # même souci d'invariance de list que pour .add() : on annote explicitement
    query_embeddings: list[PyEmbedding] = [query_vector]
    where: Where | None = {"doc_id": doc_id} if doc_id else None

    res = chroma_collection.query(
        query_embeddings=query_embeddings,
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma renvoie une liste de résultats par question ; on en envoie une -> [0]
    documents = (res["documents"] or [[]])[0]
    metadatas = (res["metadatas"] or [[]])[0]
    distances = (res["distances"] or [[]])[0]

    hits: list[tuple[Source, str]] = []
    rows = zip(documents, metadatas, distances)

    for ref, (text, meta, dist) in enumerate(rows, start=1):
        source = Source.model_validate({
            **meta,  # doc_id, source, page, chunk_index (checksum, start_word ignorés)
            "ref": ref,
            "distance": dist,
            "excerpt": text[:EXCERPT_CHARS],
        })
        hits.append((source, text))
    return hits
