from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdf_text(pdf_path):
    """Extract raw text from a PDF file."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    """Split text into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_text(text)
    return chunks

if __name__ == "__main__":
    pdf_path = "test_notes.pdf"  # we'll point this at your real notes next

    print("Extracting text from PDF...")
    raw_text = load_pdf_text(pdf_path)
    print(f"Extracted {len(raw_text)} characters\n")

    print("Chunking text...")
    chunks = chunk_text(raw_text)
    print(f"Created {len(chunks)} chunks\n")

    print("--- First 3 chunks ---")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i+1} ({len(chunk)} chars):")
        print(chunk)
        print("-" * 40)