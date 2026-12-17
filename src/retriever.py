import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "chroma_store"

load_dotenv(BASE_DIR / ".env")  # loads OPENAI_API_KEY from .env if present


# 1. LOAD ---- read each transcript, throw away the VTT timestamps
def load_transcripts(data_dir=DATA_DIR):
    docs = []
    for path in sorted(Path(data_dir).glob("*.vtt")):
        lines = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip().lstrip("\ufeff")
                if not line or line.startswith("WEBVTT") or "-->" in line:
                    continue
                lines.append(line)
        text = " ".join(lines)

        match = re.search(r"Session[ _]*(\d+)", path.name)
        session = int(match.group(1)) if match else path.stem

        docs.append(Document(page_content=text, metadata={"session": session}))

    return docs


# 2. BUILD ---- chunk, embed once, and keep it on disk so we don't re-embed
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def load_store(docs=None, db_dir=DB_DIR, collection_name="transcripts"):
    db_dir = Path(db_dir)
    embeddings = get_embeddings()

    if (db_dir / "chroma.sqlite3").exists():
        vs = Chroma(
            collection_name=collection_name,
            persist_directory=str(db_dir),
            embedding_function=embeddings,
        )
        if vs.get(limit=1)["ids"]:
            return vs

    # Store missing or empty: build it from the transcripts.
    if docs is None:
        docs = load_transcripts()
    if not docs:
        raise ValueError(f"No transcripts found in {DATA_DIR} to build the vector store.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(db_dir),
    )


def build_retriever(k=5):
    return load_store().as_retriever(search_kwargs={"k": k})


# 3. TRY IT ---- python src/retriever.py
if __name__ == "__main__":
    retriever = build_retriever()
    results = retriever.invoke("aws")
    for r in results:
        print(f"[Session {r.metadata['session']}] {r.page_content[:150]}...\n")
