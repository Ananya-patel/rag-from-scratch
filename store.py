import PyPDF2
import faiss
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer


def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page_num, page in enumerate(reader.pages):
            text += f"\n--- Page {page_num + 1} ---\n"
            text += page.extract_text()
    return text


def split_into_chunks(text, chunk_size=1000, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append({
            "text": chunk,
            "start_char": start,
            "end_char": end,
            "chunk_id": len(chunks)
        })
        start += chunk_size - overlap
    return chunks


def build_and_save_index(chunks, embeddings, index_path="faiss_index"):
    """
    Build a FAISS index from embeddings and save to disk.
    Also saves the original chunk texts separately.
    """
    os.makedirs(index_path, exist_ok=True)

    # ---- Build FAISS index ----
    dimension = embeddings.shape[1]  # 384
    
    # IndexFlatL2 = exact search using L2 (euclidean) distance
    # Flat = brute force, checks every vector
    # L2 = distance metric (lower = more similar)
    index = faiss.IndexFlatL2(dimension)
    
    # FAISS needs float32 specifically
    embeddings_f32 = np.array(embeddings).astype("float32")
    
    # Add all vectors to the index
    index.add(embeddings_f32)
    
    print(f"FAISS index built with {index.ntotal} vectors")

    # ---- Save index to disk ----
    faiss.write_index(index, f"{index_path}/index.faiss")
    print(f"Index saved to {index_path}/index.faiss")

    # ---- Save chunks separately ----
    # FAISS only stores vectors, not the original text
    # We need to save chunks so we can retrieve text later
    with open(f"{index_path}/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    print(f"Chunks saved to {index_path}/chunks.pkl")


def load_index(index_path="faiss_index"):
    """Load FAISS index and chunks from disk"""
    index = faiss.read_index(f"{index_path}/index.faiss")
    with open(f"{index_path}/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def search_index(query, index, chunks, model, top_k=3):
    """
    Search the FAISS index for most relevant chunks.
    
    query:  the user's question as text
    top_k:  how many chunks to return
    """
    # Embed the query
    query_embedding = model.encode([query]).astype("float32")
    
    # Search — returns distances and indices of nearest vectors
    distances, indices = index.search(query_embedding, top_k)
    
    results = []
    for distance, idx in zip(distances[0], indices[0]):
        results.append({
            "chunk": chunks[idx],
            "distance": float(distance),
            # Convert L2 distance to a 0-1 similarity score
            "similarity": float(1 / (1 + distance))
        })
    
    return results


if __name__ == "__main__":
    print("Loading model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Extracting and chunking...")
    text = extract_text_from_pdf("document.pdf")
    chunks = split_into_chunks(text, chunk_size=1000, overlap=100)
    print(f"Total chunks: {len(chunks)}")

    print("Embedding chunks...")
    chunk_texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(chunk_texts, show_progress_bar=True)

    print("\nBuilding and saving FAISS index...")
    build_and_save_index(chunks, embeddings)

    # ---- Test: load from disk and search ----
    print("\n=== TESTING LOAD FROM DISK ===")
    index, loaded_chunks = load_index()
    print(f"Loaded index with {index.ntotal} vectors")

    # Test 3 different questions
    questions = [
        "What is Shinto religion?",
        "What is the kimono?",
        "What sports are popular in Japan?"
    ]

    for question in questions:
        print(f"\nQuestion: '{question}'")
        results = search_index(question, index, loaded_chunks, model, top_k=2)
        for i, result in enumerate(results):
            print(f"  Result {i+1} (similarity: {result['similarity']:.4f}):")
            print(f"  {result['chunk']['text'][:150]}...")