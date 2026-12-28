
import json
import logging
from pathlib import Path
from typing import Any

import torch
from FlagEmbedding import BGEM3FlagModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "chunks"
OUTPUT_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "embedded"

MODEL_NAME = "BAAI/bge-m3"

BATCH_SIZE = 8
MAX_LENGTH = 8192
EXPECTED_DIMENSION = 1024

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def load_model():
    """BGE-M3 modelini yuklaydi."""

    use_fp16 = torch.cuda.is_available()

    logger.info("Model yuklanmoqda: %s", MODEL_NAME)
    logger.info("CUDA mavjud: %s", use_fp16)

    model = BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=use_fp16
    )

    return model


def load_json(file_path: Path) -> dict[str, Any]:
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(file_path: Path, data: dict[str, Any]):
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


def generate_embeddings(
    model,
    chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Chunk matnlarini embedding vektorlariga aylantiradi."""

    texts = [
        str(chunk.get("text", "")).strip()
        for chunk in chunks
    ]

    if not texts:
        return []

    if any(not text for text in texts):
        raise ValueError("Bo‘sh matnli chunk topildi.")

    results = []

    # Katta hujjatlarda xotirani tejash uchun batch ishlatiladi.
    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]
        batch_chunks = chunks[start:start + BATCH_SIZE]

        output = model.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            max_length=MAX_LENGTH
        )

        vectors = output["dense_vecs"]

        for chunk, vector in zip(batch_chunks, vectors):
            vector_list = vector.tolist()

            if len(vector_list) != EXPECTED_DIMENSION:
                raise ValueError(
                    f"Embedding o‘lchami noto‘g‘ri: "
                    f"{len(vector_list)}"
                )

            embedded_chunk = dict(chunk)
            embedded_chunk["embedding"] = vector_list
            embedded_chunk["embedding_model"] = MODEL_NAME
            embedded_chunk["embedding_dimension"] = len(vector_list)

            results.append(embedded_chunk)

        logger.info(
            "Embedding: %s / %s",
            min(start + BATCH_SIZE, len(texts)),
            len(texts)
        )

    return results


def process_document(model, file_path: Path):
    """Bitta hujjatning barcha chunklarini embedding qiladi."""

    data = load_json(file_path)
    chunks = data.get("chunks", [])

    if not isinstance(chunks, list):
        raise ValueError("JSON ichida chunks ro‘yxati topilmadi.")

    embedded_chunks = generate_embeddings(model, chunks)

    result = {
        "document_id": data.get("document_id"),
        "source_file": data.get("source_file"),
        "document_code": data.get("document_code"),
        "document_title": data.get("document_title"),
        "total_chunks": len(embedded_chunks),
        "embedding_model": MODEL_NAME,
        "embedding_dimension": EXPECTED_DIMENSION,
        "chunks": embedded_chunks
    }

    output_path = OUTPUT_DIR / file_path.name
    save_json(output_path, result)

    return len(embedded_chunks)


def main():
    files = sorted(INPUT_DIR.glob("*.json"))

    if not files:
        logger.warning("Chunks papkasida JSON fayllar topilmadi.")
        return

    logger.info("Topilgan hujjatlar: %s", len(files))

    model = load_model()

    success_count = 0
    failed_count = 0
    total_chunks = 0

    for file_path in files:
        try:
            count = process_document(model, file_path)

            success_count += 1
            total_chunks += count

            logger.info(
                "Tayyor: %s | Embeddinglar: %s",
                file_path.name,
                count
            )

        except Exception as error:
            failed_count += 1
            logger.exception(
                "Xatolik: %s | %s",
                file_path.name,
                error
            )

    logger.info("=" * 50)
    logger.info("Jami hujjatlar: %s", len(files))
    logger.info("Muvaffaqiyatli: %s", success_count)
    logger.info("Xatolik: %s", failed_count)
    logger.info("Jami embeddinglar: %s", total_chunks)
    logger.info("Natijalar: %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
