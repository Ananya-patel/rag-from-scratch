#  RAG System From Scratch

> Project 2 of my RAG Mastery Journey — building toward full RAG systems.

A fully working Retrieval Augmented Generation (RAG) system built from 
scratch — no LangChain, no abstractions. Every component hand-built and 
understood line by line.

Upload any PDF → ask questions → get answers grounded in your document.

---

##  What This Project Taught Me

- **Embeddings:** How text becomes vectors that capture meaning
- **Cosine similarity:** How meaning distance is measured mathematically  
- **FAISS:** How vectors are stored and searched at scale
- **Grounding:** How to prevent LLM hallucination via prompt design
- **The full RAG loop:** Chunk → Embed → Store → Retrieve → Generate

---

##  Architecture — Built From Scratch
```
PDF
 ↓
chunk.py      → split into 1000-char overlapping chunks
 ↓
embed.py      → convert each chunk to 384-dim vector
 ↓
store.py      → save vectors to FAISS index on disk
 ↓
retrieve.py   → embed query → find nearest chunks
 ↓
generate.py   → chunks + question → Groq → grounded answer
 ↓
app.py        → Streamlit UI tying everything together
```

**No LangChain. No magic. Every line written and understood.**

---

##  Key Numbers From This Build

| Metric | Value |
|---|---|
| Document size | 63,607 characters |
| Chunk size | 1,000 chars with 100 overlap |
| Total chunks | 71 |
| Embedding dimensions | 384 |
| Vector search time | <50ms |
| Hallucination on out-of-scope questions | 0% |

---

##  Tech Stack

| Component | Tool | Why |
|---|---|---|
| LLM | LLaMA 3.1 8B via Groq | Free, fast |
| Embeddings | all-MiniLM-L6-v2 | Local, no API needed |
| Vector store | FAISS | Simple, runs locally |
| PDF parsing | PyPDF2 | Lightweight |
| UI | Streamlit | Fast to build |

---

##  Setup & Run Locally

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/rag-from-scratch.git
cd rag-from-scratch
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Set up environment variables**
```
GROQ_API_KEY=your-groq-api-key-here
```
Get a free key at [console.groq.com](https://console.groq.com)

**5. Run the app**
```bash
streamlit run app.py
```

---

##  Project Structure
```
project2/
├── chunk.py        # Smart chunking with overlap
├── embed.py        # Embeddings + similarity exploration  
├── store.py        # FAISS index building and persistence
├── retrieve.py     # Vector search and chunk retrieval
├── generate.py     # Complete RAG pipeline
├── app.py          # Streamlit chat interface
├── requirements.txt
└── README.md
```

---

##  Key Insight: Why Grounding Matters
```python
# This prompt prevents hallucination
"Answer using ONLY the context provided.
If the answer is not in the context, say so."
```

Test: Ask "What is the capital of France?" — the system correctly 
says it doesn't know, even though the LLM knows it's Paris.
Similarity score was ~0.34 vs 0.55+ for real document questions.
Low score = honest refusal. This is RAG doing its job.

---

##  RAG Mastery Journey

| Project | Topic | Status |
|---|---|---|
| Project 1 | Document Analysis Using LLMs |  Complete |
| **Project 2** | **RAG System From Scratch** | **Complete** |
| Project 3 | Multi-Document RAG | 🔄 Next |

---
LIVE LINK :
https://rag-from-scratch-ucmvbbycnodvqfvnee9jjg.streamlit.app/