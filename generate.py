import os
import faiss
import pickle
import numpy as np
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()


# ---- Load everything once at startup ----
def load_rag_components(index_path="faiss_index"):
    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Loading FAISS index...")
    index = faiss.read_index(f"{index_path}/index.faiss")

    print("Loading chunks...")
    with open(f"{index_path}/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    print(f"Ready. {index.ntotal} chunks indexed.\n")
    return model, index, chunks


# ---- Retrieval ----
def retrieve(query, model, index, chunks, top_k=3):
    query_embedding = model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)

    results = []
    for distance, idx in zip(distances[0], indices[0]):
        results.append({
            "text": chunks[idx]["text"],
            "chunk_id": chunks[idx]["chunk_id"],
            "similarity": float(1 / (1 + distance))
        })
    return results


# ---- Generation ----
def generate(query, retrieved_chunks):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    # Build context from retrieved chunks
    context = ""
    for i, chunk in enumerate(retrieved_chunks):
        context += f"\n--- Source {i+1} ---\n"
        context += chunk["text"]

    # This prompt is the heart of RAG
    # "ONLY use the context" = prevents hallucination
    # "If not in context, say so" = honest fallback
    prompt = f"""You are a helpful assistant. Answer the question using ONLY 
the context provided below. If the answer is not in the context, 
say "I don't have enough information to answer that."

Context:
{context}

Question: {query}

Answer:"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# ---- Full RAG pipeline ----
def rag(query, model, index, chunks, top_k=3):
    print(f"\nQuestion: {query}")
    print("-" * 50)

    # Step 1: Retrieve
    print("Step 1: Retrieving relevant chunks...")
    retrieved = retrieve(query, model, index, chunks, top_k)
    
    for i, chunk in enumerate(retrieved):
        print(f"  Chunk {i+1} (similarity: {chunk['similarity']:.4f}): "
              f"{chunk['text'][:80]}...")

    # Step 2: Generate
    print("\nStep 2: Generating answer with Groq...")
    answer = generate(query, retrieved)

    print(f"\nAnswer: {answer}")
    return answer


if __name__ == "__main__":
    model, index, chunks = load_rag_components()

    # Test with 4 questions — mix of good and bad
    questions = [
        "What is Shinto and what do its followers believe?",
        "What is the kimono and when did it develop?",
        "What sports are popular in Japan?",
        "What is the capital of France?"  # ← not in document
    ]

    for question in questions:
        rag(question, model, index, chunks)
        print("\n" + "=" * 60)