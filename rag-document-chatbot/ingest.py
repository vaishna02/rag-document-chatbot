"""Step 1: read documents -> split into chunks -> embed -> store in ChromaDB."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config


def load_documents():
    """Read every .txt and .pdf file inside the data folder."""
    documents = []
    for path in sorted(Path(config.DATA_DIR).iterdir()):
        if path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8")
            documents.append(Document(page_content=text, metadata={"source": path.name}))
        elif path.suffix.lower() == ".pdf":
            for number, page in enumerate(PdfReader(path).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={"source": path.name, "page": number},
                    ))
    return documents


def split_documents(documents):
    """Cut long text into small overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def build_database(chunks, embeddings):
    """Delete old data, then save the new chunks (so re-running never duplicates)."""
    Chroma(collection_name=config.COLLECTION,
           persist_directory=config.DB_DIR).delete_collection()
    return Chroma.from_documents(
        chunks,
        embeddings,
        collection_name=config.COLLECTION,
        persist_directory=config.DB_DIR,
    )


def main():
    documents = load_documents()
    if not documents:
        print("No readable .txt or .pdf files found in the data folder.")
        return
    chunks = split_documents(documents)
    build_database(chunks, GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL))
    print(f"Done! Loaded {len(documents)} document(s)/page(s) "
          f"and stored {len(chunks)} chunks in '{config.DB_DIR}'.")


if __name__ == "__main__":
    main()
