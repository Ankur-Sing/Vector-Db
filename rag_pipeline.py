import requests
from embedding_service import embed

LLM_URL = "http://localhost:11434/api/generate"

MODEL = "llama3.2"

def ask_question(question, vector_db):

    q_embedding = embed(question)

    docs = vector_db.search(q_embedding, k=3)

    context = "\n".join([
        d["metadata"]["text"]
        for d in docs
    ])

    prompt = f"""
Answer using ONLY this context:

{context}

Question:
{question}
"""

    response = requests.post(
        LLM_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]