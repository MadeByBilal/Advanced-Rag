# 🧠 Advanced RAG — Production-Grade Pipeline

A **Retrieval-Augmented Generation (RAG)** pipeline that reads a PDF, understands it, and answers questions about it — the way production systems do.

> **The upgrade:** Basic RAG just splits pages and grabs the top similar chunks. This pipeline uses **semantic chunking**, **hybrid search** (vectors + keywords), **result fusion**, and **AI reranking** to find the *right* context before generating an answer.

---

## 🏗️ The Big Picture

```
 BEFORE (naive RAG)                          AFTER (this project)
┌─────────────────────────┐                ┌─────────────────────────────────────┐
│  PDF → page splits      │                │  PDF → semantic chunks              │
│  → ChromaDB             │                │  → Qdrant (vectors) + BM25 (keyword)│
│  → raw top-k            │                │  → RRF fusion                       │
│  → LLM answer ⚠️ messy   │                │  → Cross-encoder rerank             │
└─────────────────────────┘                │  → LLM answer ✅ grounded           │
                                           └─────────────────────────────────────┘
```

---

## 🔄 How the Pipeline Works

```
  ┌──────────┐      ┌──────────────┐      ┌──────────────────────────────┐
  │  PDF 📄  │ ───▶ │  1. SEMANTIC │ ───▶ │  2. BUILD TWO INDEXES        │
  │ (atomic  │      │  CHUNKING    │      │                              │
  │  habits) │      │  (find topic │      │   🧲 Qdrant   = dense vectors│
  └──────────┘      │   boundaries)│      │   📇 BM25     = keyword index│
                    └──────────────┘      └──────────────┬───────────────┘
                                                         │
                    ┌─────────────────────────────────────▼─────┐
                    │         3. HYBRID RETRIEVAL               │
                    │   "cues + routines + rewards"             │
                    │        ↓               ↓                 │
                    │   Qdrant top-10    BM25 top-10            │
                    │        └───────┬──────┘                   │
                    │                ▼                          │
                    │      RRF FUSION (merge rankings)          │
                    └───────────────────────────────────────────┘
                                         │
                    ┌────────────────────▼──────────────────────┐
                    │  4. CROSS-ENCODER RERANK  (top 10 → top 3)│
                    │  "Is this chunk REALLY relevant?"         │
                    └────────────────────┬──────────────────────┘
                                         │
                    ┌────────────────────▼──────────────────────┐
                    │  5. GENERATION (Ollama qwen3:8b)          │
                    │  "Answer ONLY from this context..."       │
                    │          💬 final answer                  │
                    └───────────────────────────────────────────┘
```

---

## ⚙️ Installation

```bash
# 1. Install Python dependencies
pip install qdrant-client rank-bm25 sentence-transformers pymupdf numpy requests

# 2. (Optional) RAGAS evaluation
pip install ragas datasets

# 3. Install Ollama (local LLM server) → https://ollama.com
#    Pull the models used by the pipeline
ollama pull nomic-embed-text      # embeddings (768-dim)
ollama pull qwen3:8b              # answer generation

# 4. Run it (place your PDF next to rag.py first)
python rag.py
```

---

## 🚀 Usage

```bash
python rag.py
```

```text
[1/4] Loading PDF...
  Loaded 234 pages

[2/4] Semantic chunking...
  Embedding 6,412 sentences for chunking...
  234 pages → 392 semantic chunks

[3/4] Building indexes...

[4/4] Querying...
──────────────────────────────────
Query: how to make habits
...answer from the book...

Query: what is the habit loop
...answer from the book...
```

---

## 🧠 What Makes It "Advanced"?

### 1. Semantic Chunking (not page splitting)

Pages are arbitrary — a paragraph can be split mid-sentence across two pages. This pipeline:

```
1. Flatten pages → sentences
2. Embed every sentence
3. If the NEXT sentence is semantically different (similarity < 0.82)
   → topic shift → start a new chunk 🧩
4. Tiny orphan chunks get merged into their neighbors
```

### 2. Hybrid Retrieval — Two Brains, One Answer

| Index | Type | Good At | Example |
|-------|------|---------|---------|
| 🧲 **Qdrant** | Dense vectors (semantic) | Meaning & synonyms | "reward system" finds "dopamine spike" |
| 📇 **BM25** | Sparse keywords (literal) | Exact terms | "cue routine reward" hits verbatim |

### 3. RRF Fusion — Fair Merging ⚖️

Dense and keyword scores live on different scales (can't compare directly). **Reciprocal Rank Fusion** instead combines *positions*:

```
score(doc) = Σ  1 / (k + rank)      # k = 60 (standard constant)
```

### 4. Cross-Encoder Reranking 🎯

| Encoder | How it scores | Cost |
|---------|---------------|------|
| Bi-encoder (indexing) | Query & chunk embedded **separately** | cheap ⚡ |
| Cross-encoder (rerank) | Query & chunk scored **together** | accurate 🎯 |

The pipeline gets the best of both: **hybrid search** pulls 10 cheap candidates → **cross-encoder** picks the best 3.

### 5. Guarded Generation 🛡️

```text
"Answer using ONLY the context below.
 If the answer isn't there, say 'I don't know'."
```

No hallucination — the LLM is forced to stay grounded in the retrieved chunks.

---

## 📊 Evaluating Quality (RAGAS)

Four objective metrics:

| Metric | Answers the Question | Checks For |
|--------|---------------------|------------|
| **Faithfulness** | Is the answer grounded in context? | ✋ No hallucination |
| **Answer Relevancy** | Does it address the question? | 🎯 On-topic |
| **Context Precision** | Are retrieved chunks relevant? | 🎳 Fewer irrelevant hits |
| **Context Recall** | Does context contain the truth? | 📚 Nothing missing |

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

result = evaluate(
    Dataset.from_dict({"question": test_qs, "answer": answers, "contexts": contexts}),
    metrics=[faithfulness, answer_relevancy, context_precision],
)
print(result)
```

> ⚠️ **Note:** RAGAS's default judge uses OpenAI. For a fully-local setup, wrap your Ollama model in a LangChain-compatible interface (separate setup). A cheap OpenAI key just for eval works too.

---

## 🔧 Configuration Cheat Sheet

Change these constants at the top of `rag.py`:

| Setting | Default | Meaning |
|---------|---------|---------|
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `GEN_MODEL` | `qwen3:8b` | Ollama generation model |
| `VECTOR_DIM` | `768` | Embedding size (must match model) |
| `RETRIEVAL_TOP_K` | `10` | Candidates fetched from both indexes |
| `FINAL_TOP_K` | `3` | Chunks actually sent to the LLM |
| `SIM_THRESHOLD` | `0.82` | Lower = bigger chunks · Higher = more, smaller chunks |

---

## 🗄️ Going to Production

By default Qdrant runs **in-memory** (data vanishes on restart). For persistence:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

```python
# rag.py line ~101 — swap this:
qdrant = QdrantClient(":memory:")
# for this:
qdrant = QdrantClient(url="http://localhost:6333")
```

---

## 🗂️ Project Structure

```
Advanced-Rag/
├── rag.py               # The entire pipeline (chunking → indices → retrieve → rerank → generate)
├── atomic_habits.pdf    # Sample PDF (the book "Atomic Habits")
└── README.md            # You are here 👋
```

---

## ✨ Why Production RAG Works This Way

> *"Retrieve a broad set **cheaply**, then rerank that small set **accurately** — this is how production RAG at most companies actually works."*

This two-stage design keeps costs low (1 cross-encoder call per 10 candidates, not per 600 chunks) while maximizing answer quality.