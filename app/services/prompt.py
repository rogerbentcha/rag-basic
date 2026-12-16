from app.services.retrieve import Source


def build_user_prompt(question: str, hits: list[tuple[Source, str]]) -> str:
    # Contexte d'abord, question à la fin : les petits modèles suivent mieux
    # la consigne quand la question est la dernière chose qu'ils lisent.
    context = "\n\n".join(
        f"[{s.ref}] ({s.source}, page {s.page})\n{text}" for s, text in hits
    )
    return f"Extraits :\n\n{context}\n\nQuestion : {question}"
