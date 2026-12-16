from dataclasses import dataclass

from app.constants import CHUNK_OVERLAP, CHUNK_SIZE
from app.services.parsing import Page

@dataclass
class Chunk:
    text: str
    document: str
    chunk_overlap: int
    metadata: dict
    chunk_size: int = 0


def chuncking(doc_name: str, pages: list[Page]) -> list[Chunk]:
    chunks: list[Chunk] = []

    for page in pages:
        # chunking strategy
        c = fixed_size_chuncking(
            text=page.content,
            size=CHUNK_SIZE, overlap=CHUNK_OVERLAP,
            doc_name=doc_name)

        # garder la page d'origine pour pouvoir citer la source dans /ask
        for chunk in c:
            chunk.metadata["page"] = page.page_number

        chunks.extend(c)

    return chunks



# Découper par taille fixe
def fixed_size_chuncking(
    text:str,
    doc_name: str,
    size:int = 320,
    overlap:int = 48
) -> list[Chunk]:

    if size <= 0:
        raise ValueError("size  must be > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap must ve in [0, chunk size]")

    chuncks: list[Chunk] =  []
    words = text.split()
    step: int = size - overlap

    for index, start in  enumerate(range(0, len(words), step)):
        window = words[start:start + size]
        chuncks.append(Chunk(
           text=" ".join(window),
           document=doc_name,
           chunk_overlap=overlap,
           metadata={"chunk_index": index, "start_word": start},
           chunk_size=len(window)))

        # len(words), pas len(text) : on compte en mots, pas en caractères
        if start + size >= len(words):
            break

    return chuncks



# Découper par phrase
# Découpage par section: Document structuré
# Découpage Récursif
