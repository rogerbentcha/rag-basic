import asyncio
import logging

from chromadb.api.types import PyEmbedding, Where
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.services.db import chroma_collection
from app.services.embeding import Embedding, EmbeddingError
from app.services.llm import LLM, LLMError

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/ask"
)

_EXCERPT_CHARS = 300

SYSTEM_PROMPT = "\n".join([
    "Tu es un assistant qui répond aux questions à partir d'extraits de documents.",
    "Règles :",
    "- Réponds uniquement avec les informations des extraits fournis. N'invente rien.",
    "- Cite tes sources avec leur numéro entre crochets, par ex. [1] ou [2][3],"
    " juste après l'information concernée.",
    "- Si les extraits ne permettent pas de répondre, dis-le clairement"
    ' ("Je ne trouve pas cette information dans les documents.") au lieu de deviner.',
    "- Réponds dans la langue de la question, de façon claire et concise.",
])


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(
        default=5, ge=1, le=20, description="Nombre de chunks envoyés au LLM"
    )
    doc_id: str | None = Field(
        default=None, description="Limiter la recherche à un document"
    )


class Source(BaseModel):
    ref: int                # le numéro [n] cité dans la réponse
    doc_id: str
    source: str             # nom du fichier
    page: int
    chunk_index: int
    distance: float         # plus petit = plus proche de la question
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    model: str
    sources: list[Source]


def _retrieve(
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
            "excerpt": text[:_EXCERPT_CHARS],
        })
        hits.append((source, text))
    return hits


def _build_user_prompt(question: str, hits: list[tuple[Source, str]]) -> str:
    # Contexte d'abord, question à la fin : les petits modèles suivent mieux
    # la consigne quand la question est la dernière chose qu'ils lisent.
    context = "\n\n".join(
        f"[{s.ref}] ({s.source}, page {s.page})\n{text}" for s, text in hits
    )
    return f"Extraits :\n\n{context}\n\nQuestion : {question}"


@router.post("", response_model=AskResponse)
async def ask(body: AskRequest) -> AskResponse:
    
    # 1. Vectoriser la question
    try:
        async with Embedding() as embedder:
            query_vector = await embedder.embed_query(body.question)
    except EmbeddingError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e

    # 2. Retrieval: les chunks les plus proches dans Chroma
    try:
        hits = await asyncio.to_thread(
            _retrieve, query_vector, body.top_k, body.doc_id
        )
    except Exception as e:
        logger.exception("chroma query failed")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"Chroma indisponible : {e}"
        ) from e

    if not hits:
        if body.doc_id:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, f"Document {body.doc_id} inconnu"
            )
        # collection vide : inutile d'appeler le LLM sans contexte
        return AskResponse(
            answer="Aucun document n'est indexé pour l'instant.",
            model="",
            sources=[],
        )

    logger.info(
        "ask %r -> %d chunks (distances %.3f..%.3f)",
        body.question[:80], len(hits), hits[0][0].distance, hits[-1][0].distance,
    )

    # 3. Génération : le LLM répond à partir des extraits uniquement
    try:
        async with LLM() as llm:
            answer = await llm.chat(
                system=SYSTEM_PROMPT,
                user=_build_user_prompt(body.question, hits),
            )
            model = llm.model
    except LLMError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e

    return AskResponse(answer=answer, model=model, sources=[s for s, _ in hits])
