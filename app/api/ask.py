import asyncio
import logging

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.constants import SYSTEM_PROMPT
from app.services.embeding import Embedding, EmbeddingError
from app.services.llm import LLM, LLMError
from app.services.prompt import build_user_prompt
from app.services.retrieve import Source, retrieve

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ask")

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(
        default=5, ge=1, le=20, description="Nombre de chunks envoyés au LLM"
    )
    doc_id: str | None = Field(
        default=None, description="Limiter la recherche à un document"
    )


class AskResponse(BaseModel):
    answer: str
    model: str
    sources: list[Source]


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
            retrieve, query_vector, body.top_k, body.doc_id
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
                user=build_user_prompt(body.question, hits),
            )
            model = llm.model
    except LLMError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e

    return AskResponse(answer=answer, model=model, sources=[s for s, _ in hits])
