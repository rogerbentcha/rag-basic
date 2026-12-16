import os
import re
from pathlib import Path


# --- Ollama -----------------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text-v2-moe")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

# nomic-embed-text-v2 est entraîné avec des préfixes de tâche :
# sans eux, la qualité de la recherche baisse nettement.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


# --- Chroma -----------------------------------------------------------------
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8001"))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "rag_basic")


# --- Upload / parsing -------------------------------------------------------
UPLOAD_DIR = Path("app/documents")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
PDF_MAGIC = b"%PDF-"

DEHYPHEN = re.compile(r"(\w)-\n(\w)")
SOFT_BREAK = re.compile(r"(?<![.!?:;])\n(?=[a-zà-ÿ])")
WS = re.compile(r"[ \t\u00a0]+")


# --- Chunking ---------------------------------------------------------------
CHUNK_SIZE = 280
CHUNK_OVERLAP = 32


# --- /ask -------------------------------------------------------------------
EXCERPT_CHARS = 300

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
