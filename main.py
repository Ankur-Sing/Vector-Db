from fastapi import FastAPI
from pydantic import BaseModel

from hnsw_engine import HNSWEngine
from embedding_service import embed

app = FastAPI()

db = HNSWEngine()

class Document(BaseModel):
    title: str
    text: str

@app.get("/")
def home():
    return {"status": "running"}

@app.post("/insert")
def insert_document(doc: Document):

    vector = embed(doc.text)

    db.insert(vector, {
        "title": doc.title,
        "text": doc.text
    })

    return {"message": "Inserted"}

@app.get("/search")
def search(q: str):

    q_vec = embed(q)

    results = db.search(q_vec)

    return results