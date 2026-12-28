
import json
import re
import hashlib
import logging
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "cleaned"
METADATA_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "metadata_extracted"
OUTPUT_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "chunks"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
MIN_CHUNK_SIZE = 100

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def load_metadata(file_path: Path) -> dict[str, Any]:
    """Metadata JSON faylini yuklaydi."""

    if not file_path.exists():
        return {}

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def clean_text(text: str) -> str:
    """Chunking oldidan ortiqcha bo‘sh joylarni tozalaydi."""

    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_long_paragraph(paragraph: str) -> list[str]:
    """Katta paragrafni gaplar bo‘yicha kichik qismlarga ajratadi."""

    if len(paragraph) <= CHUNK_SIZE:
        return [paragraph]

    sentences = re.split(r"(?<=[.!?])\s+", paragraph)

    pieces = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        if len(sentence) > CHUNK_SIZE:
            if current:
                pieces.append(current)
                current = ""

            # Juda uzun gapni majburiy ravishda kesish.
            for start in range(0, len(sentence), CHUNK_SIZE):
                pieces.append(sentence[start:start + CHUNK_SIZE])

            continue

        candidate = f"{current} {sentence}".strip()

        if len(candidate) <= CHUNK_SIZE:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)

    return pieces



def create_page_chunks(text: str) -> list[str]:
    """Bitta sahifa matnidan overlap bilan chunklar yaratadi."""

    text = clean_text(text)

    if not text:
        return []

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    if len(paragraphs) <= 1:
        paragraphs = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

    parts = []

    for paragraph in paragraphs:
        parts.extend(split_long_paragraph(paragraph))

    chunks = []
    current = ""

    for part in parts:
        candidate = f"{current}\n\n{part}".strip()

        if len(candidate) <= CHUNK_SIZE:
            current = candidate
            continue

        if current:
            chunks.append(current)

        # Oldingi chunk oxiridan overlap olinadi.
        overlap = current[-CHUNK_OVERLAP:] if current else ""

        # Partning o‘zi katta bo‘lsa, overlap hajmini kamaytiramiz.
        max_overlap = max(0, CHUNK_SIZE - len(part))
        overlap = overlap[-max_overlap:] if max_overlap else ""

        current = f"{overlap}\n\n{part}".strip() if overlap else part

    if current:
        chunks.append(current)

    return [
        chunk for chunk in chunks
        if len(chunk.strip()) >= MIN_CHUNK_SIZE
    ]


def make_chunk_id(
    document_id: str,
    page_number: int,
    chunk_index: int,
    text: str
) -> str:
    """Chunk uchun barqaror SHA-256 ID yaratadi."""

    raw = (
        f"{document_id}|{page_number}|"
        f"{chunk_index}|{text}"
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def process_document(file_path: Path) -> dict[str, Any]:
    with file_path.open("r", encoding="utf-8") as file:
        document = json.load(file)

    metadata_path = METADATA_DIR / file_path.name
    metadata = load_metadata(metadata_path)

    document_id = str(
        document.get("document_id")
        or metadata.get("document_id")
        or file_path.stem
    )

    pages = document.get("pages", [])

    if not isinstance(pages, list):
        raise ValueError("JSON ichida pages ro‘yxati topilmadi.")

    all_chunks = []

    for page_index, page in enumerate(pages, start=1):
        if isinstance(page, dict):
            page_text = str(page.get("text", ""))

            # PDF sahifa raqami 1 dan boshlanadi.
            page_number = page.get(
                "page_number",
                page.get("page", page_index)
            )
        elif isinstance(page, str):
            page_text = page
            page_number = page_index
        else:
            continue

        page_chunks = create_page_chunks(page_text)

        for chunk_index, chunk_text in enumerate(page_chunks, start=1):
            chunk_id = make_chunk_id(
                document_id=document_id,
                page_number=int(page_number),
                chunk_index=chunk_index,
                text=chunk_text
            )

            all_chunks.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "document_code": metadata.get("document_code"),
                "document_title": metadata.get("title"),
                "document_year": metadata.get("year"),
                "pdf_page_number": int(page_number),
                "chunk_index": chunk_index,
                "text": chunk_text,
                "character_count": len(chunk_text)
            })

    return {
        "document_id": document_id,
        "source_file": file_path.name,
        "document_code": metadata.get("document_code"),
        "document_title": metadata.get("title"),
        "total_chunks": len(all_chunks),
        "chunk_settings": {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "min_chunk_size": MIN_CHUNK_SIZE
        },
        "chunks": all_chunks
    }


def main():
    files = sorted(INPUT_DIR.glob("*.json"))

    if not files:
        logger.warning("Cleaned papkasida JSON fayllar topilmadi.")
        return

    success_count = 0
    failed_count = 0
    total_chunks = 0

    logger.info("Topilgan hujjatlar: %s", len(files))

    for file_path in files:
        try:
            result = process_document(file_path)

            output_path = OUTPUT_DIR / file_path.name

            with output_path.open("w", encoding="utf-8") as file:
                json.dump(
                    result,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            success_count += 1
            total_chunks += result["total_chunks"]

            logger.info(
                "Tayyor: %s | Chunklar: %s",
                file_path.name,
                result["total_chunks"]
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
    logger.info("Jami chunklar: %s", total_chunks)
    logger.info("Natijalar: %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
