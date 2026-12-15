import logging

from fastapi import FastAPI
from app.api import ask, documents


logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s:     %(name)s - %(message)s",
)
logging.getLogger("app").setLevel(logging.INFO)  # nos modules app.* : INFO+

app = FastAPI()

# Router
app.include_router(ask.router)
app.include_router(documents.router)

@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.get("/health")
def get_health():
    return "Ok"

