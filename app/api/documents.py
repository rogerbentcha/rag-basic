import asyncio
import logging
from pathlib import Path
from uuid import uuid4

from chromadb.api.types import Metadata, PyEmbedding
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from app.services.db import chroma_collection
from app.services.embeding import Embedding, EmbeddingError
from app.services.parsing import ParsingError, upload, parse
from app.services.chuncking import chuncking

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("app/documents")
UPLOAD_DIR.mkdir(exist_ok=True)

router = APIRouter(
    prefix="/documents"
)


def _find_by_checksum(checksum: str) -> Metadata | None:
    """Métadonnées d'un chunk déjà indexé pour ce fichier, sinon None."""
    found = chroma_collection.get(
        where={"checksum": checksum}, limit=1, include=["metadatas"]
    )
    metadatas = found["metadatas"]
    return metadatas[0] if metadatas else None


@router.post("")
async def ingest(file: UploadFile = File()):
    doc_id = str(uuid4())
    dest = UPLOAD_DIR / f"{doc_id}.pdf"
    filename = file.filename or dest.name

    # persist file on disque (lève 415 / 413 elle-même)
    checksum = await upload(dest, file)

    try:
        # Idempotence : même contenu = même checksum -> pas de doublons dans Chroma
        existing = await asyncio.to_thread(_find_by_checksum, checksum)
        if existing is not None:
            dest.unlink(missing_ok=True)
            return {
                "doc_id": existing["doc_id"],
                "filename": existing["source"],
                "checksum": checksum,
                "already_indexed": True,
            }

        # Parsing
        try:
            pages = await asyncio.to_thread(parse, dest)
        except ParsingError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e

        # Chunking
        chunks = await asyncio.to_thread(chuncking, filename, pages)
        if not chunks:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "Aucun texte à indexer"
            )

        # Embeding
        try:
            async with Embedding() as embedder:
                vectors = await embedder.embed_documents([c.text for c in chunks])
        except EmbeddingError as e:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e

        # Vector DB
        # chromadb attend List[PyEmbedding] ; list est invariant, donc on annote
        # explicitement pour que list[list[float]] soit accepté.
        embeddings: list[PyEmbedding] = list(vectors)
        metadatas: list[Metadata] = [
            {
                "doc_id": doc_id,
                "source": filename,
                "checksum": checksum,
                "page": c.metadata["page"],
                "chunk_index": i,
                "start_word": c.metadata["start_word"],
            }
            for i, c in enumerate(chunks)
        ]
        try:
            await asyncio.to_thread(
                chroma_collection.add,
                ids=[f"{doc_id}-{i}" for i in range(len(chunks))],
                embeddings=embeddings,
                documents=[c.text for c in chunks],
                metadatas=metadatas,
            )
        except Exception as e:
            logger.exception("chroma add failed for %s", doc_id)
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, f"Chroma indisponible : {e}"
            ) from e

    except BaseException:
        # pas de PDF orphelin sur disque si l'ingestion échoue
        dest.unlink(missing_ok=True)
        raise

    logger.info("ingested %s (%s): %d pages, %d chunks", filename, doc_id, 
        len(pages), len(chunks))
    
    return {
        "doc_id": doc_id,
        "filename": filename,
        "pages": len(pages),
        "chunks": len(chunks),
        "size": dest.stat().st_size,
        "checksum": checksum,
        "already_indexed": False,
    }
