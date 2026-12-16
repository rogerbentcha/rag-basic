import chromadb
from chromadb.api import ClientAPI

from app.constants import CHROMA_HOST, CHROMA_PORT, COLLECTION_NAME


class DBError(Exception):
    pass


class DB:
    def __init__(self, host: str = CHROMA_HOST, port: int = CHROMA_PORT):
        self.host = host
        self.port = port

    def create_client(self) -> ClientAPI:
        # Serveur Chroma lancé par docker-compose
        try:
            client = chromadb.HttpClient(host=self.host, port=self.port)
            client.heartbeat()
        except Exception as e:
            raise DBError(
                f"Chroma injoignable sur {self.host}:{self.port} ({e!r}). "
                "Est-ce que `docker compose up -d` tourne ?"
            ) from e
        return client


chroma_client = DB().create_client()
chroma_collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
