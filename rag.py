"""
Production RAG — Upgraded Pipeline
Before: page splits → ChromaDB → raw top-k → LLM
After:  semantic chunks → Qdrant + BM25 → RRF fusion → cross-encoder rerank → LLM

Install:
    pip install qdrant-client rank-bm25 sentence-transformers pymupdf numpy requests
"""

import re
import requests
import numpy as np
import fitz  # pymupdf
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# ─── CONFIG ───────────────────────────────────────────────────────────────────
EMBED_MODEL     = "nomic-embed-text"
GEN_MODEL       = "qwen3:8b"
COLLECTION      = "prod_rag"
VECTOR_DIM      = 768    # nomic-embed-text output dim
RETRIEVAL_TOP_K = 10     # fetch this many from both indexes, rerank → FINAL_TOP_K
FINAL_TOP_K     = 3
SIM_THRESHOLD   = 0.82   # lower = bigger chunks | higher = more (smaller) chunks


# ─── EMBEDDING ────────────────────────────────────────────────────────────────
def embed(text: str) -> list[float]:
    r = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
    )
    return r.json()["embedding"]


def cosine_sim(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ─── SEMANTIC CHUNKING ────────────────────────────────────────────────────────
def semantic_chunk(pages: list[str]) -> list[str]:
    """
    Your original code splits by page — that's arbitrary.
    A paragraph about habits could span two pages, so you'd cut it in half.

    This approach:
      1. Flatten pages → sentences
      2. Embed each sentence
      3. Walk through: if consecutive sentence similarity drops below threshold
         → start a new chunk (topic shift detected)
      4. Merge tiny orphan chunks into their neighbors

    Trade-off: slower indexing (1 embed call per sentence).
    That's a one-time cost — retrieval stays fast.
    """
    sentences = []
    for page in pages:
        for s in re.split(r"(?<=[.!?])\s+", page.strip()):
            s = s.strip()
            if len(s) > 30:  # skip noise/headers/page numbers
                sentences.append(s)

    if not sentences:
        return pages

    print(f"  Embedding {len(sentences)} sentences for chunking...")
    vecs = [embed(s) for s in sentences]

    chunks, current = [], [sentences[0]]
    for i in range(1, len(sentences)):
        if cosine_sim(vecs[i - 1], vecs[i]) >= SIM_THRESHOLD:
            current.append(sentences[i])
        else:
            # semantic break — save chunk, start new one
            chunks.append(" ".join(current))
            current = [sentences[i]]
    chunks.append(" ".join(current))

    # merge tiny orphan chunks (< 80 chars) into previous neighbor
    merged = []
    for c in chunks:
        if merged and len(c) < 80:
            merged[-1] += " " + c
        else:
            merged.append(c)

    print(f"  {len(pages)} pages → {len(merged)} semantic chunks")
    return merged


# ─── QDRANT SETUP (DENSE INDEX) ───────────────────────────────────────────────
def build_qdrant(chunks: list[str]) -> QdrantClient:
    """
    In-memory for local dev — data lives in RAM, gone on restart.
    For persistent: docker run -p 6333:6333 qdrant/qdrant
    Then swap: QdrantClient(":memory:") → QdrantClient(url="http://localhost:6333")
    """
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
    )

    print(f"  Indexing {len(chunks)} chunks into Qdrant...")
    points = [
        PointStruct(id=i, vector=embed(c), payload={"text": c})
        for i, c in enumerate(chunks)
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    return client


# ─── BM25 SETUP (SPARSE/KEYWORD INDEX) ────────────────────────────────────────
def build_bm25(chunks: list[str]) -> BM25Okapi:
    """
    BM25 = classic keyword search (think: what Google used to be).
    Catches exact keyword matches that semantic search misses.
    e.g. query "cue routine reward" → BM25 nails it, embeddings might drift.
    """
    return BM25Okapi([c.lower().split() for c in chunks])


# ─── HYBRID RETRIEVAL WITH RRF FUSION ─────────────────────────────────────────
def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """
    Reciprocal Rank Fusion — merges ranked lists without needing scores to be
    on the same scale (BM25 scores and cosine scores are incomparable directly).

    Formula: score(doc) = sum(1 / (k + rank)) across all lists
    k=60 is the standard constant that dampens outliers.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def hybrid_retrieve(
    query: str,
    chunks: list[str],
    qdrant: QdrantClient,
    bm25: BM25Okapi,
    top_k: int = RETRIEVAL_TOP_K,
) -> list[tuple[str, int]]:
    # Dense retrieval — semantic similarity via Qdrant
    results = qdrant.query_points(
        collection_name=COLLECTION,
        query=embed(query),
        limit=top_k
    )
    dense_hits = results.points
    dense_ids  = [h.id for h in dense_hits]

    # Sparse retrieval — keyword match via BM25
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_ids    = list(np.argsort(bm25_scores)[::-1][:top_k])

    # Fuse both ranked lists → unified ranking
    fused_ids = rrf_fuse([dense_ids, bm25_ids])[:top_k]
    return [(chunks[i], i) for i in fused_ids if i < len(chunks)]


# ─── CROSS-ENCODER RERANKING ──────────────────────────────────────────────────
# Downloads ~85MB on first run, cached after that
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(
    query: str,
    candidates: list[tuple[str, int]],
    top_k: int = FINAL_TOP_K,
) -> list[str]:
    """
    Bi-encoder (embeddings) scores query and chunk SEPARATELY then compares.
    Cross-encoder scores them TOGETHER — much more accurate, but expensive.

    That's why the pipeline is:
      1. Hybrid retrieve broad set (top 10) cheaply
      2. Rerank that small set accurately with cross-encoder
      3. Pass top 3 to LLM

    This is how production RAG at most companies actually works.
    """
    pairs  = [(query, text) for text, _ in candidates]
    scores = _reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [text for (text, _), _ in ranked[:top_k]]


# ─── GENERATION ───────────────────────────────────────────────────────────────
def ask(query: str, chunks: list[str], qdrant: QdrantClient, bm25: BM25Okapi) -> str:
    print(f"\nQuery: {query}")

    candidates = hybrid_retrieve(query, chunks, qdrant, bm25)
    print(f"  Retrieved {len(candidates)} candidates via hybrid search")

    top_chunks = rerank(query, candidates)
    print(f"  Reranked → top {len(top_chunks)} passed to LLM")

    context = "\n\n---\n\n".join(top_chunks)
    prompt  = (
        "Answer using ONLY the context below. "
        "If the answer isn't there, say 'I don't know'.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )
    res = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": GEN_MODEL, "prompt": prompt, "stream": False},
    )
    return res.json()["response"]


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n[1/4] Loading PDF...")
    pages = [p.get_text() for p in fitz.open("atomic_habits.pdf")]
    print(f"  Loaded {len(pages)} pages")

    print("\n[2/4] Semantic chunking...")
    chunks = semantic_chunk(pages)

    print("\n[3/4] Building indexes...")
    qdrant = build_qdrant(chunks)
    bm25   = build_bm25(chunks)

    print("\n[4/4] Querying...\n" + "─" * 50)
    print(ask("how to make habits", chunks, qdrant, bm25))
    print(ask("what is the habit loop", chunks, qdrant, bm25))


# ─── RAGAS EVAL (BONUS — needs: pip install ragas datasets) ───────────────────
"""
RAGAS measures your RAG pipeline objectively. 4 metrics:
  - Faithfulness:       is the answer grounded in retrieved context? (no hallucination)
  - Answer Relevancy:   does the answer actually address the question?
  - Context Precision:  are retrieved chunks relevant to the query?
  - Context Recall:     do chunks contain the ground-truth answer?

Usage — paste this in a separate eval script:

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

test_qs = [
    "What is the habit loop?",
    "How do you build a new habit?",
]

data = {"question": [], "answer": [], "contexts": []}
for q in test_qs:
    candidates = hybrid_retrieve(q, chunks, qdrant, bm25)
    top        = rerank(q, candidates)
    ans        = ask(q, chunks, qdrant, bm25)
    data["question"].append(q)
    data["answer"].append(ans)
    data["contexts"].append(top)

result = evaluate(Dataset.from_dict(data), metrics=[faithfulness, answer_relevancy, context_precision])
print(result)

NOTE: RAGAS by default calls OpenAI to judge. To run it locally with Ollama,
you need to wrap your model in a LangChain-compatible interface — that's a
separate setup. For now, use RAGAS with a cheap OpenAI key just for eval,
keep Ollama for the actual RAG pipeline.
"""