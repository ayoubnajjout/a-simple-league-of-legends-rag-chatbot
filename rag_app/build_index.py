import shutil
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import config
from prepare_data import get_chunks


def build_index():
    chunks = get_chunks()
    if not chunks:
        print("No chunks found. Add .txt files to the data/ folder.")
        return

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cuda"},
    )

    if config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(config.CHROMA_DIR),
        collection_name=config.COLLECTION_NAME,
    )
    print(f"Done. {db._collection.count()} chunks stored.")


build_index()
