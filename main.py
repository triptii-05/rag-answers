"""Answer questions using only the text files in the docs folder."""
import math
import os
import sys
from pathlib import Path

from pydantic import BaseModel

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
EMBED_MODEL = "gemini-embedding-2"
DOCS = Path(__file__).parent / "docs"
NOT_FOUND = "Not in the documents."


class Answer(BaseModel):
    found: bool
    answer: str
    sources: list[int]  # passage numbers used


def chunk(text: str, size: int = 80, overlap: int = 20) -> list[str]:
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def load_chunks(folder: Path = DOCS) -> list[tuple[str, str]]:
    return [
        (path.name, piece)
        for path in sorted(folder.glob("*.txt"))
        for piece in chunk(path.read_text(encoding="utf-8"))
        if piece
    ]


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


class Gemini:
    def __init__(self):
        from google import genai

        self.client = genai.Client()  # reads GEMINI_API_KEY

    def embed(self, text: str) -> list[float]:
        result = self.client.models.embed_content(model=EMBED_MODEL, contents=text)
        return result.embeddings[0].values

    def generate(self, prompt: str) -> str:
        interaction = self.client.interactions.create(
            model=MODEL,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": Answer.model_json_schema(),
            },
        )
        return interaction.output_text


def retrieve(question, index, ai, top_k=3):
    q = ai.embed(f"task: question answering | query: {question}")
    scored = [(cosine(q, vector), name, text) for name, text, vector in index]
    return sorted(scored, reverse=True)[:top_k]


def ask(question, index, ai) -> str:
    passages = retrieve(question, index, ai)
    context = "\n".join(f"[{i}] ({name}) {text}" for i, (_, name, text) in enumerate(passages, 1))
    prompt = (
        "Answer the question using ONLY the passages below. "
        "If they do not contain the answer, set found to false. "
        "List the numbers of the passages you used in sources.\n\n"
        f"Passages:\n{context}\n\nQuestion: {question}"
    )
    result = Answer.model_validate_json(ai.generate(prompt))
    used = [n for n in result.sources if 1 <= n <= len(passages)]

    # An answer with no valid source is not trusted
    if result.found and used:
        cited = ", ".join(f"[{n}] {passages[n - 1][1]}" for n in used)
        output = f"Answer: {result.answer}\nSources: {cited}"
    else:
        output = f"Answer: {NOT_FOUND}"

    shown = "\n".join(
        f"[{i}] {name} (score {score:.2f}): {text}"
        for i, (score, name, text) in enumerate(passages, 1)
    )
    return f"{output}\n\nRetrieved passages:\n{shown}"


def build_index(ai):
    chunks = load_chunks()
    if not chunks:
        sys.exit("Add at least one .txt file to the docs folder.")
    return [(name, text, ai.embed(f"title: {name} | text: {text}")) for name, text in chunks]


if __name__ == "__main__":
    ai = Gemini()
    index = build_index(ai)
    while True:
        question = input("\nQuestion (Enter to quit): ").strip()
        if not question:
            break
        print(ask(question, index, ai))
