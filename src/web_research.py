from google import genai
from google.genai import types
from src.config import GEMINI_API_KEY, CHAT_MODEL


def web_research(question: str) -> dict:
    client = genai.Client(api_key=GEMINI_API_KEY)

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=f"""
Research the following question using current public web information.

Question:
{question}

Give a concise research summary based on the web results.
Do not invent facts.
""",
        config=types.GenerateContentConfig(
            tools=[
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ]
        ),
    )

    result = {
        "answer": response.text,
        "sources": []
    }

    metadata = response.candidates[0].grounding_metadata

    if metadata and metadata.grounding_chunks:
        for chunk in metadata.grounding_chunks:
            if chunk.web:
                result["sources"].append({
                    "title": chunk.web.title,
                    "url": chunk.web.uri
                })

    return result


if __name__ == "__main__":
    result = web_research(
        "What are current supply chain risks affecting automotive electronics?"
    )

    print("WEB RESEARCH:")
    print(result["answer"])

    print("\nWEB SOURCES:")
    for source in result["sources"]:
        print(source)
