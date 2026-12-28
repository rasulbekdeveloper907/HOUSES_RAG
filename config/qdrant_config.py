from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QDRANT_PATH = PROJECT_ROOT / "qdrant_local"

COLLECTION_NAME = "SHNQ_DOCUMENTS"

VECTOR_SIZE = 1024
DISTANCE = "Cosine"

BATCH_SIZE = 64