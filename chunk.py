import PyPDF2


def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page_num, page in enumerate(reader.pages):
            text += f"\n--- Page {page_num + 1} ---\n"
            text += page.extract_text()
    return text


def split_into_chunks(text, chunk_size=1000, overlap=100):
    """
    Split text into overlapping chunks.
    
    chunk_size: how many characters per chunk
    overlap: how many characters to repeat between chunks
    """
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
        # Move forward by chunk_size MINUS overlap
        # This is what creates the overlap
        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    print("Extracting text...")
    text = extract_text_from_pdf("document.pdf")
    print(f"Total characters: {len(text)}")

    print("\nChunking with overlap...")
    chunks = split_into_chunks(text, chunk_size=1000, overlap=100)
    print(f"Total chunks: {len(chunks)}")

    # Show first 3 chunks so you can see the overlap
    print("\n=== CHUNK 1 (last 100 chars) ===")
    print(repr(chunks[0]["text"][-100:]))

    print("\n=== CHUNK 2 (first 100 chars) ===")
    print(repr(chunks[1]["text"][:100]))

    print("\n--- Notice those 100 chars are identical ---")
    print("\nChunk overlap working?", 
          chunks[0]["text"][-100:] == chunks[1]["text"][:100])