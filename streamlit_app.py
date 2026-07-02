import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from step2_chunking import load_pdf_text, chunk_text
from step3_embedding import build_vectorstore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

load_dotenv()

st.set_page_config(page_title="Chat With Your Notes", page_icon="📄")
st.title("📄 Chat With Your Notes")
st.caption("Upload a PDF, ask questions, get answers grounded in your document — not the LLM guessing.")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chunks" not in st.session_state:
    st.session_state.chunks = None

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None and st.session_state.vectorstore is None:
    with st.spinner("Reading and indexing your PDF... (first time loads the embedding model, ~30s)"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        raw_text = load_pdf_text(tmp_path)
        chunks = chunk_text(raw_text)
        st.session_state.chunks = chunks
        st.session_state.vectorstore = build_vectorstore(chunks, persist_directory="chroma_db_streamlit")

        os.remove(tmp_path)

    st.success(f"Indexed {len(chunks)} chunks from your PDF. Ask away!")

if st.session_state.vectorstore is not None:
    if st.button("📋 Summarize this document"):
        with st.spinner("Summarizing..."):
            summary_context = "\n\n".join(st.session_state.chunks[:5])
            summary_prompt = f"""Based on this excerpt from the beginning of a document, 
give a short summary of what the document appears to be about (2-3 sentences):

{summary_context}

Summary:"""
            llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
            summary = llm.invoke(summary_prompt).content
            st.info(summary)

if st.session_state.vectorstore is not None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about your notes...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                relevant_docs = st.session_state.vectorstore.similarity_search(question, k=4)
                context = "\n\n".join([doc.page_content for doc in relevant_docs])

                prompt = f"""Answer the question using ONLY the context below.
Do NOT use any information you know from general training. Do NOT blend outside knowledge with the context.
If the answer isn't explicitly in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}

Answer:"""

                llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
                response = llm.invoke(prompt)
                answer = response.content

                st.markdown(answer)

                with st.expander("View source chunks used"):
                    for i, doc in enumerate(relevant_docs):
                        st.markdown(f"**Chunk {i+1}:** {doc.page_content[:300]}...")

        st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("Upload a PDF above to get started.")