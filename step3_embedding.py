from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from step2_chunking import load_pdf_text, chunk_text

def build_vectorstore(chunks, persist_directory="chroma_db"):
    """Embed chunks and store them in ChromaDB."""
    print("Loading embedding model (first run downloads it, ~90MB)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("Embedding and storing chunks in ChromaDB...")
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB at ./{persist_directory}")
    return vectorstore

if __name__ == "__main__":
    pdf_path = "test_notes.pdf"

    raw_text = load_pdf_text(pdf_path)
    chunks = chunk_text(raw_text)

    vectorstore = build_vectorstore(chunks)

    # quick retrieval test
    query = "What is PCA?"
    print(f"\n--- Testing retrieval for: '{query}' ---")
    results = vectorstore.similarity_search(query, k=3)
    for i, doc in enumerate(results):
        print(f"\nResult {i+1}:")
        print(doc.page_content[:200], "...")
        print("-" * 40)