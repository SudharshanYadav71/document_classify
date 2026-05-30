from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from processor import DocumentProcessor
from vector_search import VectorSearch

app = FastAPI(title="Document Classifier API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

processor = DocumentProcessor()
vector_search = VectorSearch()


class ClassifyRequest(BaseModel):
    text: str
    top_k: Optional[int] = 3


class ClassifyResponse(BaseModel):
    category: str
    confidence: float
    explanation: str
    keywords: list[str]
    scores: dict[str, float]
    word_count: int
    char_count: int
    model: str


@app.get("/")
def root():
    return {"status": "ok", "message": "Document Classifier API is running"}


@app.post("/classify", response_model=ClassifyResponse)
def classify_document(req: ClassifyRequest):
    if not req.text or len(req.text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Text too short to classify")

    try:
        # Preprocess
        cleaned = processor.preprocess(req.text)
        keywords = processor.extract_keywords(cleaned, top_n=8)

        # Embed & classify via vector search (TF-IDF + cosine similarity)
        result = vector_search.classify(cleaned, top_k=req.top_k)

        return ClassifyResponse(
            category=result["category"],
            confidence=result["confidence"],
            explanation=result["explanation"],
            keywords=keywords,
            scores=result["scores"],
            word_count=len(req.text.split()),
            char_count=len(req.text),
            model="tfidf-cosine-v1",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/categories")
def get_categories():
    return {"categories": vector_search.get_categories()}


@app.get("/health")
def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
