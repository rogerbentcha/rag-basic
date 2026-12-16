import hashlib
import logging
import unicodedata
import re
from dataclasses import dataclass, field
from pathlib import Path
from fastapi import HTTPException, UploadFile, status
import pypdfium2 as pdfium

from app.constants import DEHYPHEN, MAX_UPLOAD_BYTES, PDF_MAGIC, SOFT_BREAK, WS

logger = logging.getLogger(__name__)

# Minimun de character dans une page pour la considérer comme vide
_MIN_PAGE_CHAR = 20

@dataclass
class Page:
    content: str
    page_number: int
    metadata: dict
    char_count: int = 0


class ParsingError(Exception):
    pass


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = DEHYPHEN.sub(r"\1\2", text)       # archi-\ntecture -> architecture
    text = SOFT_BREAK.sub(" ", text)         # recolle les phrases coupées
    text = WS.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def parse(dest: Path) -> list[Page]:
    """Synchrone et CPU-bound : à appeler via asyncio.to_thread()."""
    logger.info("parsing %s", dest)
    pages: list[Page] = []

    try:
        pdf = pdfium.PdfDocument(dest)
    except pdfium.PdfiumError as e:
        # en-tête %PDF- valide mais fichier corrompu / chiffré
        raise ParsingError(f"PDF illisible : {e}") from e

    try:
        if len(pdf) == 0:
            raise ParsingError("PDF sans page")

        for i in range(len(pdf)):
            page = pdf[i]
            try:
                textpage = page.get_textpage()
                try:
                    raw = textpage.get_text_range()
                finally:
                    textpage.close()
            finally:
                page.close()

            content = normalize(raw)
            pages.append(Page(
                content=content,
                page_number=i + 1,
                metadata={},
                char_count=len(content),
            ))
    finally:
        pdf.close()

    empty = [p.page_number for p in pages if p.char_count < _MIN_PAGE_CHAR]
    if len(empty) == len(pages):
        raise ParsingError("Aucune couche texte : PDF probablement scanné, OCR requis")
    if empty:
        logger.warning("pages sans texte exploitable: %s", empty)

    logger.info("parsed %s: %d pages, %d chars",
                dest, len(pages), sum(p.char_count for p in pages))
    return pages

async def upload(dest: Path, file: UploadFile) -> str:
    sha = hashlib.sha256()
    total = 0
    first = True

    try:
        with dest.open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                if first:
                    if not chunk.startswith(PDF_MAGIC):
                        raise HTTPException(
                            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            "Le fichier n'est pas un PDF",
                        )
                    first = False

                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        f"Fichier > {MAX_UPLOAD_BYTES // 1024 // 1024} Mo",
                    )

                sha.update(chunk)
                f.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)   # pas de fichier partiel qui traîne
        raise                          # sinon l'ingestion continue sans fichier


    return sha.hexdigest()   # identité du document, pour l'idempotence
