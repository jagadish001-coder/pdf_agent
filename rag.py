import os
from groq import Groq
from vectorstore import search_chunks
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask_question(question):
    print(f"\nSearching relevant chunks for: {question}")
    chunks = search_chunks(question)
    context = "\n\n".join(chunks)
    prompt = f"""You are a helpful research assistant.
Use the following context from a research paper to answer the question.
Be specific and cite details from the context.

Context:
{context}

Question: {question}

Answer:"""
    print("Sending to Groq...")
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    print("=== Testing RAG Pipeline ===")
    questions = [
        "What is the main contribution of this paper?",
        "What is the attention mechanism?",
        "What datasets were used for evaluation?"
    ]
    for question in questions:
        print(f"\nQ: {question}")
        answer = ask_question(question)
        print(f"A: {answer}")
        print("-" * 50)
