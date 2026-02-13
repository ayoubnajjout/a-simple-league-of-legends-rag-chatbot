from pathlib import Path

DATA_DIR        = Path(__file__).parent / "data"
CHROMA_DIR      = Path(__file__).parent / "chroma_db"

CHUNK_SIZE      = 800
CHUNK_OVERLAP   = 150

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LMSTUDIO_URL    = "http://localhost:1234/v1"

TOP_K           = 5
COLLECTION_NAME = "league_of_legends"
