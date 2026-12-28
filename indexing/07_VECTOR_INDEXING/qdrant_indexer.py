import json
import logging
import math
import sys
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config.qdrant_config import (
    QDRANT_PATH,
    COLLECTION_NAME,
    VECTOR_SIZE,
    DISTANCE,
    BATCH_SIZE,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "embedded"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def get_distance():
    """Config'dagi distance nomini Qdrant qiymatiga aylantiradi."""

    distance_map = {
        "Cosine": models.Distance.COSINE,
        "Euclid": models.Distance.EUCLID,
        "Dot": models.Distance.DOT,
    }

    if DISTANCE not in distance_map:
        raise ValueError(f"Noto‘g‘ri distance qiymati: {DISTANCE}")

    return distance_map[DISTANCE]


def create_qdrant_client() -> QdrantClient:
    """Local Qdrant bazasiga ulanish."""

    QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(QDRANT_PATH))


def create_collection(client: QdrantClient):
    """Collection mavjud bo‘lmasa yaratadi."""

    if client.collection_exists(COLLECTION_NAME):
        info = client.get_collection(COLLECTION_NAME)
        vectors_config = info.config.params.vectors

        # Ushbu loyiha bitta unnamed dense vector ishlatadi.
        if not isinstance(vectors_config, models.VectorParams):
            raise ValueError(
                "Mavjud collection vector konfiguratsiyasi "
                "kutilgan formatga mos emas."
            )

        if vectors_config.size != VECTOR_SIZE:
            raise ValueError(
                f"Collection dimension: {vectors_config.size}, "
                f"kerakli dimension: {VECTOR_SIZE}. "
                "Collection'ni tekshirish kerak."
            )

        logger.info("Collection mavjud: %s", COLLECTION_NAME)
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=get_distance()
        )
    )

    logger.info("Collection yaratildi: %s", COLLECTION_NAME)


def create_payload_indexes(client: QdrantClient):
    """Tezkor metadata filtrlash uchun payload indexlar."""

    index_fields = {
        "document_id": models.PayloadSchemaType.KEYWORD,
        "document_code": models.PayloadSchemaType.KEYWORD,
        "document_year": models.PayloadSchemaType.INTEGER,
        "pdf_page_number": models.PayloadSchemaType.INTEGER,
    }

    for field_name, field_type in index_fields.items():
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name=field_name,
            field_schema=field_type,
            wait=True
        )


def load_json(file_path: Path) -> dict[str, Any]:
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def create_point_id(chunk: dict[str, Any]) -> str:
    """Chunk uchun Qdrant qabul qiladigan barqaror UUID yaratadi."""

    chunk_id = chunk.get("chunk_id")

    if not chunk_id:
        raise ValueError("Chunk ichida chunk_id mavjud emas.")

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"houses-rag:{chunk_id}"
        )
    )


def prepare_point(
    chunk: dict[str, Any],
    document: dict[str, Any]
) -> models.PointStruct:
    """Chunk ma’lumotidan Qdrant point tayyorlaydi."""

    vector = chunk.get("embedding")

    if not isinstance(vector, list):
        raise ValueError("Embedding list formatida emas.")

    if len(vector) != VECTOR_SIZE:
        raise ValueError(
            f"Embedding dimension {len(vector)}, "
            f"kutilgani {VECTOR_SIZE}"
        )

    vector = [float(value) for value in vector]

    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding ichida NaN yoki Infinity bor.")

    payload = {
        "chunk_id": chunk.get("chunk_id"),
        "document_id": chunk.get("document_id")
            or document.get("document_id"),
        "document_code": chunk.get("document_code")
            or document.get("document_code"),
        "document_title": chunk.get("document_title")
            or document.get("document_title"),
        "document_year": chunk.get("document_year"),
        "pdf_page_number": chunk.get("pdf_page_number"),
        "chunk_index": chunk.get("chunk_index"),
        "text": chunk.get("text", ""),
        "character_count": chunk.get("character_count"),
        "embedding_model": chunk.get("embedding_model")
            or document.get("embedding_model"),
        "source_file": document.get("source_file"),
    }

    # Qdrant payload ichida null qiymatlarni saqlamaymiz.
    payload = {
        key: value
        for key, value in payload.items()
        if value is not None
    }

    if not payload.get("text"):
        raise ValueError("Chunk matni bo‘sh.")

    return models.PointStruct(
        id=create_point_id(chunk),
        vector=vector,
        payload=payload
    )


def index_document(
    client: QdrantClient,
    file_path: Path
) -> int:
    """Bitta hujjat chunklarini Qdrant'ga yuklaydi."""

    document = load_json(file_path)
    chunks = document.get("chunks", [])

    if not isinstance(chunks, list):
        raise ValueError("JSON ichida chunks ro‘yxati topilmadi.")

    indexed_count = 0

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        points = [
            prepare_point(chunk, document)
            for chunk in batch
        ]

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        indexed_count += len(points)

        logger.info(
            "%s: %s / %s",
            file_path.name,
            indexed_count,
            len(chunks)
        )

    return indexed_count


def main():
    files = sorted(INPUT_DIR.glob("*.json"))

    if not files:
        logger.warning("Embedded papkasida JSON fayllar topilmadi.")
        return

    client = create_qdrant_client()

    try:
        create_collection(client)
        create_payload_indexes(client)

        success_count = 0
        failed_count = 0
        total_points = 0

        for file_path in files:
            try:
                count = index_document(client, file_path)

                success_count += 1
                total_points += count

                logger.info(
                    "Yuklandi: %s | Points: %s",
                    file_path.name,
                    count
                )

            except Exception:
                failed_count += 1
                logger.exception("Xatolik: %s", file_path.name)

        info = client.get_collection(COLLECTION_NAME)

        logger.info("=" * 50)
        logger.info("Hujjatlar: %s", len(files))
        logger.info("Muvaffaqiyatli: %s", success_count)
        logger.info("Xatolik: %s", failed_count)
        logger.info("Yuborilgan points: %s", total_points)
        logger.info("Qdrant point count: %s", info.points_count)
        logger.info("Collection: %s", COLLECTION_NAME)

    finally:
        client.close()


if __name__ == "__main__":
    main()
