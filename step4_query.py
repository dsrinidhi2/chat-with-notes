import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

load_dotenv()  # reads GROQ_API_KEY from .env

def load_vectorstore(persist_directory="chroma_db"):
    """Load an already-built ChromaDB from disk."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    return vectorstore

def answer_question(question, vectorstore, k=4):
    """Retrieve relevant chunks, then ask Groq to answer using only those chunks."""
    # Step 1: Retrieve
    relevant_docs = vectorstore.similarity_search(question, k=k)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Step 2: Build a grounded prompt
    prompt = f"""Answer the question using ONLY the context below. 
If the answer isn't in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}

Answer:"""

    # Step 3: Query Groq
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    response = llm.invoke(prompt)

    return response.content, relevant_docs

if __name__ == "__main__":
    vectorstore = load_vectorstore()

    question = "What is Principal Component Analysis and why is it used?"
    print(f"Question: {question}\n")

    answer, sources = answer_question(question, vectorstore)

    print("--- Answer ---")
    print(answer)

    print("\n--- Sources used (first 100 chars each) ---")
    for i, doc in enumerate(sources):
        print(f"{i+1}. {doc.page_content[:100]}...")