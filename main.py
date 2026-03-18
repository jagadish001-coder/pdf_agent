import os
from ingest import ingest_pdf
from vectorstore import store_chunks, search_chunks
from rag import ask_question

def main():
    print("=" * 50)
    print("   PDF Q&A Agent")
    print("=" * 50)

    pdf_path = input("\nEnter PDF file path (e.g. papers/1706.03762.pdf): ").strip()

    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        return

    print("\nLoading and processing PDF...")
    chunks = ingest_pdf(pdf_path)
    store_chunks(chunks)
    print("\nPDF ready! You can now ask questions.")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(question)
        print(f"\nAgent: {answer}")
        print("-" * 50)

if __name__ == "__main__":
    main()
