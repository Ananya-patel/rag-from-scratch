import os
import faiss
import pickle
import numpy as np
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import PyPDF2

load_dotenv()


# ---- Core RAG functions ----

def extract_text_from_pdf(pdf_file):
    text = ""
    reader = PyPDF2.PdfReader(pdf_file)
    for page_num, page in enumerate(reader.pages):
        text += f"\n--- Page {page_num + 1} ---\n"
        text += page.extract_text()
    return text


def split_into_chunks(text, chunk_size=1000, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append({
            "text": text[start:end],
            "start_char": start,
            "chunk_id": len(chunks)
        })
        start += chunk_size - overlap
    return chunks


def build_index(chunks, model):
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings


def retrieve(query, model, index, chunks, top_k=3):
    query_emb = model.encode([query]).astype("float32")
    distances, indices = index.search(query_emb, top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        results.append({
            "text": chunks[idx]["text"],
            "chunk_id": chunks[idx]["chunk_id"],
            "similarity": float(1 / (1 + dist))
        })
    return results


def generate_answer(query, retrieved_chunks):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    context = ""
    for i, chunk in enumerate(retrieved_chunks):
        context += f"\n--- Source {i+1} ---\n{chunk['text']}\n"

    prompt = f"""You are a helpful assistant. Answer the question using ONLY 
the context provided below. If the answer is not in the context, 
say "I don't have enough information to answer that from this document."

Context:
{context}

Question: {query}

Answer:"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


# ---- Streamlit UI ----

st.set_page_config(page_title="RAG System", page_icon="🔍")
st.title("🔍 RAG — Ask Your PDF")
st.caption("Project 2 of RAG Mastery — full retrieval augmented generation from scratch")

# Load model once and cache it
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ---- Sidebar ----
with st.sidebar:
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded_file:
        with st.spinner("Processing PDF..."):
            text = extract_text_from_pdf(uploaded_file)
            chunks = split_into_chunks(text)
            index, embeddings = build_index(chunks, model)

            # Store in session state so it persists
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.doc_name = uploaded_file.name

        st.success(f"✅ Indexed {len(chunks)} chunks")
        st.info(f"📊 {len(text):,} characters extracted")

    st.divider()
    st.header("⚙️ Settings")
    top_k = st.slider("Chunks to retrieve", 1, 5, 3)
    show_sources = st.toggle("Show retrieved chunks", value=True)

# ---- Main area ----
if "chunks" not in st.session_state:
    st.info("👈 Upload a PDF in the sidebar to get started")
    st.stop()

st.subheader(f"Asking about: {st.session_state.doc_name}")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
query = st.chat_input("Ask anything about your document...")

if query:
    # Show user message
    with st.chat_message("user"):
        st.write(query)
    st.session_state.messages.append({"role": "user", "content": query})

    # Retrieve and generate
    with st.chat_message("assistant"):
        with st.spinner("Searching document..."):
            retrieved = retrieve(
                query, model,
                st.session_state.index,
                st.session_state.chunks,
                top_k
            )

        with st.spinner("Generating answer..."):
            answer = generate_answer(query, retrieved)

        st.write(answer)

        # Show sources if toggled on
        if show_sources:
            with st.expander("📚 Retrieved chunks used"):
                for i, chunk in enumerate(retrieved):
                    st.markdown(f"**Chunk {i+1}** "
                               f"(similarity: {chunk['similarity']:.4f})")
                    st.caption(chunk["text"][:300] + "...")
                    st.divider()

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })