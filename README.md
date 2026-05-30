# Document Classifier — Internship Project

A full-stack NLP document classification system using TF-IDF cosine similarity,
FastAPI backend, and React frontend.

## Project Structure

```
doc-classifier/
├── backend/
│   ├── main.py           # FastAPI app, routes
│   ├── processor.py      # Text preprocessing & keyword extraction
│   ├── vector_search.py  # TF-IDF index + cosine similarity classifier
│   └── requirements.txt
└── frontend/
    └── src/
        └── App.jsx       # React frontend (single-file, all-in-one)
```

## Architecture

```
React Frontend
    │  POST /classify { text }
    ▼
FastAPI (main.py)
    │
    ├── processor.py       → preprocess(), extract_keywords()
    └── vector_search.py   → TF-IDF vectors + cosine similarity
                               → category, confidence, scores
```

## Backend Setup

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

API will be available at http://localhost:8000
Swagger docs at http://localhost:8000/docs

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

| Method | Endpoint     | Description                    |
|--------|-------------|-------------------------------|
| POST   | /classify    | Classify a document            |
| GET    | /categories  | List all supported categories  |
| GET    | /health      | Health check                   |

### POST /classify

**Request:**
```json
{ "text": "Your document text here", "top_k": 3 }
```

**Response:**
```json
{
  "category": "Academic / Research",
  "confidence": 0.312,
  "explanation": "The document contains research-oriented language...",
  "keywords": ["methodology", "hypothesis", "dataset"],
  "scores": { "Academic / Research": 0.312, "Scientific Report": 0.198, ... },
  "word_count": 120,
  "char_count": 740,
  "model": "tfidf-cosine-v1"
}
```

## Supported Categories (12)

1. News / Journalism
2. Legal Document
3. Source Code
4. Medical / Clinical
5. Business Email
6. Academic / Research
7. Financial Report
8. Marketing / Sales
9. Technical Documentation
10. Government / Policy
11. Scientific Report
12. Personal / Informal

## How It Works

1. **Preprocessing** (`processor.py`): Lowercasing, URL/email removal, stopword filtering
2. **TF-IDF Indexing** (`vector_search.py`): Builds a vocabulary from 12 × 5 seed documents; computes IDF weights
3. **Cosine Similarity**: Query vector vs. each category prototype vector
4. **Softmax Normalization**: Converts raw scores to confidence probabilities
5. **Keyword Extraction**: Top-N most frequent non-stopword tokens

## Extending This Project

- Replace TF-IDF with `sentence-transformers` (`all-MiniLM-L6-v2`) for semantic embeddings
- Add FAISS vector index for fast nearest-neighbor search
- Implement BM25 + dense retrieval hybrid with Reciprocal Rank Fusion (RRF)
- Deploy on Hugging Face Spaces or Railway
- Add batch classification endpoint `/classify/batch`

---

## DocClassify v2 — Full ML Pipeline Prompt

> 
> **Project:** Document Classification System using Sentence Transformers + FAISS + FastAPI + React
> **Stack:** `sentence-transformers`, `faiss-cpu`, `scikit-learn`, `FastAPI`, `React`, `Python 3.10+`
> 

---

### How the Full ML Pipeline Works

**Step 1 — Data Preparation**
Training data is a labeled CSV with two columns: `text` and `label`. Each row is a document snippet with its category (e.g. "Legal Document", "Source Code", "Medical / Clinical"). You need at least 20–50 examples per category for decent accuracy. The dataset is split 80/20 into train and test sets using `train_test_split`.

**Step 2 — Sentence Transformer Embedding**
Every document is passed through `sentence-transformers` using the model `all-MiniLM-L6-v2`. This model converts raw text into a 384-dimensional dense vector that captures semantic meaning — unlike TF-IDF which only captures word frequency, this understands that "cardiac arrest" and "heart attack" are similar concepts. Embeddings are generated in batches using `model.encode(texts, batch_size=32, show_progress_bar=True)`.

**Step 3 — Training the Classifier**
The 384-dim embeddings are fed into a `scikit-learn` `LogisticRegression` classifier (or `SVC` with RBF kernel for small datasets). This learns which regions of the embedding space correspond to which document categories. The trained classifier is saved to disk using `joblib.dump(clf, "models/classifier.joblib")`.

**Step 4 — FAISS Index for Semantic Search**
In parallel, all training embeddings are indexed into a FAISS `IndexFlatIP` (inner product / cosine similarity) index. This allows nearest-neighbor lookup at inference time — given a new document's embedding, FAISS retrieves the K most similar training examples in milliseconds, even across millions of documents.

**Step 5 — Hybrid Classification at Inference**
When a new document arrives:

1. It is embedded using the same `all-MiniLM-L6-v2` model

2. `LogisticRegression` predicts the category with confidence probabilities

3. FAISS retrieves the top-5 nearest neighbors from the training set

4. Both signals are fused using Reciprocal Rank Fusion (RRF): `score = Σ 1/(k + rank_i)` where k=60

5. The final category is the one with the highest fused score

**Step 6 — FastAPI Backend**
The backend exposes a `POST /classify` endpoint. On startup it loads the saved classifier, FAISS index, and embedding model into memory. Each request preprocesses the text, runs the hybrid pipeline, and returns JSON with category, confidence, top neighbors, and score distribution.

**Step 7 — React Frontend**
The React UI sends text to the backend, animates the pipeline stages live, and displays the result — category, confidence score, keyword tags, score bar chart, and the top-3 similar training examples retrieved by FAISS.

---

### Key Commands to Run It

```
# Install dependencies
pip install sentence-transformers faiss-cpu scikit-learn fastapi uvicorn joblib pandas

# Train the model
python backend/train.py --data data/train.csv --output models/

# Start the API
uvicorn backend.main:app --reload --port 8000

# Start the frontend
cd frontend && npm install && npm run dev
```

---

### Files and What They Do

File
Purpose

`data/train.csv`
Labeled training data (text, label)

`backend/train.py`
Loads data → embeds → trains classifier → saves FAISS index

`backend/embedder.py`
Wraps `all-MiniLM-L6-v2`, handles batching and normalization

`backend/vector_search.py`
FAISS index build, save, load, and k-NN query

`backend/classifier.py`
LogisticRegression wrapper, predict with probabilities

`backend/fusion.py`
Reciprocal Rank Fusion combining classifier + FAISS scores

`backend/main.py`
FastAPI app, `/classify`, `/health`, `/categories` endpoints

`frontend/src/App.jsx`
React UI — upload, classify, display results

`models/classifier.joblib`
Saved trained classifier

`models/faiss.index`
Saved FAISS vector index

`models/label_encoder.joblib`
Saved label encoder for category names

---

### Why This Architecture

- **Sentence Transformers over TF-IDF** — semantic understanding, language-model quality, cross-lingual capable

- **FAISS over brute-force search** — scales to millions of documents with sub-millisecond lookup

- **Hybrid RRF** — classifier gives global category signal; FAISS gives local neighborhood signal; fusion is more robust than either alone

- **Joblib serialization** — models persist between restarts, no retraining needed per request

- **FastAPI** — async, auto Swagger docs at `/docs`, Pydantic validation built in

---

You can use this verbatim as your internship presentation script, README introduction, or as a system prompt when asking an AI to help you build or debug any part of the pipeline.

