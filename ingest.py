import fitz
from config import CHUNK_SIZE, CHUNK_OVERLAP

def load_pdf(file_path):
    doc = fitz.open(file_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    doc.close()
    print(f"Loaded PDF: {file_path}")
    print(f"Total characters extracted: {len(full_text)}")
    return full_text

def split_into_chunks(text):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    print(f"Total chunks created: {len(chunks)}")
    return chunks

def ingest_pdf(file_path):
    text = load_pdf(file_path)
    chunks = split_into_chunks(text)
    return chunks

if __name__ == "__main__":
    chunks = ingest_pdf("papers/sample.pdf")
    print("\n--- First chunk preview ---")
    print(chunks[0])
    print("\n--- Second chunk preview ---")
    print(chunks[1])
