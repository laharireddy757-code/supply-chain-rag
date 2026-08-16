from google import genai
from src.config import GEMINI_API_KEY, EMBEDDING_MODEL, CHAT_MODEL, TEMPERATURE

_client = None


def get_client():
    global _client

    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set in the .env file."
            )

        _client = genai.Client(api_key=GEMINI_API_KEY)

    return _client


def embed_texts(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Generate Gemini embeddings for a list of texts."""

    client = get_client()
    embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        for text in batch:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
            )

            embeddings.append(response.embeddings[0].values)

    return embeddings


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def chat(
    system_prompt: str,
    user_prompt: str,
    temperature: float = TEMPERATURE
) -> str:

    client = get_client()

    prompt = f"""
System instructions:
{system_prompt}

User question:
{user_prompt}
"""

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
    )

    return response.text