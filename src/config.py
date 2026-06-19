import os

# Chroma persistence path
CHROMA_DB_DIR = os.environ.get("CHROMA_DB_DIR", "./chroma_db")

# Chunking
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 50))

# Escalation
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", 0.45))

# Models
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-preview-09-2025")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "gemini-2.5-embed")
