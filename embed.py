import PyPDF2
from sentence_transformers import SentenceTransformer
import numpy as np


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


def cosine_similarity(vec1, vec2):
    """
    Measure similarity between two vectors.
    Returns a number between -1 and 1.
    1  = identical meaning
    0  = unrelated
    -1 = opposite meaning
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)


if __name__ == "__main__":

    # ---- Load the embedding model ----
    print("Loading embedding model...")
    print("(Downloads ~90MB on first run, cached after that)")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Model loaded!")

    # ---- Embed 3 sentences to feel what vectors look like ----
    print("\n=== UNDERSTANDING EMBEDDINGS ===")
    
    sentences = [
        "Shinto is Japan's ethnic religion focusing on kami spirits",
        "Buddhism is a major religion practiced in Japan",
        "The kimono is the traditional national garment of Japan"
    ]

    embeddings = model.encode(sentences)

    print(f"\nEach embedding is a vector of {len(embeddings[0])} numbers")
    print(f"\nFirst 10 numbers of sentence 1 vector:")
    print(embeddings[0][:10])

    # ---- Calculate similarities ----
    print("\n=== SIMILARITY SCORES ===")
    
    sim_religion = cosine_similarity(embeddings[0], embeddings[1])
    sim_different = cosine_similarity(embeddings[0], embeddings[2])

    print(f"Shinto vs Buddhism (both religions):  {sim_religion:.4f}")
    print(f"Shinto vs Kimono  (different topics): {sim_different:.4f}")
    print("\nHigher score = more similar meaning")
    print("Religion pair should score higher than religion vs clothing")

    # ---- Now embed ALL chunks ----
    print("\n=== EMBEDDING ALL CHUNKS ===")
    text = extract_text_from_pdf("document.pdf")
    chunks = split_into_chunks(text, chunk_size=1000, overlap=100)

    print(f"Embedding {len(chunks)} chunks...")
    print("(This takes ~10-15 seconds)")

    chunk_texts = [chunk["text"] for chunk in chunks]
    chunk_embeddings = model.encode(chunk_texts, show_progress_bar=True)

    print(f"\nDone! Embedding matrix shape: {chunk_embeddings.shape}")
    print(f"That means: {chunk_embeddings.shape[0]} chunks")
    print(f"Each chunk represented as {chunk_embeddings.shape[1]} numbers")

    # ---- Test retrieval manually ----
    print("\n=== MANUAL RETRIEVAL TEST ===")
    question = "What is Shinto religion?"
    print(f"Question: '{question}'")

    question_embedding = model.encode([question])[0]

    # Calculate similarity to every chunk
    similarities = []
    for i, chunk_emb in enumerate(chunk_embeddings):
        score = cosine_similarity(question_embedding, chunk_emb)
        similarities.append((score, i))

    # Sort by similarity score
    similarities.sort(reverse=True)

    print("\nTop 3 most relevant chunks:")
    for rank, (score, chunk_idx) in enumerate(similarities[:3]):
        print(f"\n--- Rank {rank+1} (score: {score:.4f}) ---")
        print(chunks[chunk_idx]["text"][:200])