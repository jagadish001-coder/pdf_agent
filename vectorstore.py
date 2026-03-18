import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from config import TOP_K_RESULTS

model = SentenceTransformer('all-MiniLM-L6-v2')

CHUNKS_PATH = "chunks.pkl"
EMBEDDINGS_PATH = "embeddings.pkl"

def store_chunks(chunks):
    print(f"Creating embeddings for {len(chunks)} chunks...")
    embeddings = model.encode(chunks)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    with open(EMBEDDINGS_PATH, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"Stored {len(chunks)} chunks successfully!")

def search_chunks(query):
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    with open(EMBEDDINGS_PATH, "rb") as f:
        embeddings = pickle.load(f)
    query_embedding = model.encode([query])[0]
    similarities = np.dot(embeddings, query_embedding) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_embedding)
    )
    top_indices = np.argsort(similarities)[::-1][:TOP_K_RESULTS]
    results = [chunks[i] for i in top_indices]
    return results

if __name__ == "__main__":
    from ingest import ingest_pdf
    chunks = ingest_pdf("papers/1706.03762.pdf")
    store_chunks(chunks)
    print("\n--- Testing search ---")
    query = "What is the attention mechanism?"
    results = search_chunks(query)
    print(f"Query: {query}")
    for i, chunk in enumerate(results):
        print(f"\n[Chunk {i+1}]")
        print(chunk[:200])
