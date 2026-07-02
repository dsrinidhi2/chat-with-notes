```markdown
# 📄 Chat With Your Notes

A Retrieval-Augmented Generation (RAG) app that lets you upload a PDF and ask questions grounded strictly in that document — not the LLM guessing from general knowledge.

## How it works

1. **Upload** a PDF through the Streamlit UI
2. **Chunk** the extracted text into ~500-character overlapping segments
3. **Embed** each chunk locally using `all-MiniLM-L6-v2` (sentence-transformers)
4. **Store** embeddings in ChromaDB (runs locally, no external vector DB needed)
5. **Query**: user question → embedded → top-4 most similar chunks retrieved → chunks + question sent to Groq (Llama 3.3 70B) → answer generated strictly from retrieved context

## Tech stack

| Component | Tool |
|---|---|
| Orchestration | LangChain |
| LLM | Groq API (Llama 3.3 70B) |
| Embeddings | `all-MiniLM-L6-v2` (local, free) |
| Vector store | ChromaDB |
| UI | Streamlit |
| PDF parsing | pypdf |

## Run locally

```bash
git clone <your-repo-url>
cd chat-with-notes
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:
```
GROQ_API_KEY=your_key_here
```

Run:
```bash
streamlit run streamlit_app.py
```

## Design decisions

- **Strict grounding, no fallback**: if the answer isn't in the document, the app says so explicitly rather than blending in general LLM knowledge. This was a deliberate choice — early versions had a "general knowledge fallback" mode, but testing revealed the model would sometimes answer from general knowledge without correctly flagging it as ungrounded (e.g., confidently listing rivers not in Karnataka when asked about a Karnataka-specific PDF that never mentioned them). Removing the fallback keeps answers trustworthy and traceable to source chunks.
- **Local embeddings**: using `all-MiniLM-L6-v2` instead of a paid embedding API keeps the pipeline fully free and works offline once downloaded.
- **Source transparency**: every answer includes an expandable "View source chunks used" section so users can verify exactly which parts of the document informed the answer.

## Known limitations

- Broad/summary questions ("what is this document about?") don't retrieve well with pure chunk-level similarity search — solved here with a separate "Summarize this document" button that reads the opening chunks directly instead of doing vector search.
- No OCR — scanned/image-only PDFs won't extract text.
- Re-uploading a new PDF requires a page refresh (session state isn't reset automatically).

## Future improvements

- Add OCR support for scanned documents
- Multi-document support (chat across several PDFs at once)
- Swap similarity search for hybrid search (keyword + vector) to improve broad-question retrieval
```