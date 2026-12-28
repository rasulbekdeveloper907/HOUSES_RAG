
import json
import re
import logging
from pathlib import Path
from datetime import datetime
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "cleaned"
OUTPUT_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "metadata_extracted"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# SHNQ, SHNK, QMQ va ularning kirillcha variantlari
DOCUMENT_CODE_PATTERN = re.compile(
    r"\b(?:SHNQ|SHNK|QMQ|KMK|KMQ|ШНҚ|ШНК|ҚМҚ|КМК)"
    r"\s*[-№]?\s*[\d./\-]+",
    re.IGNORECASE
)

YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")

# Masalan: 1.1, 1.2.3, 2.4.1
CLAUSE_PATTERN = re.compile(
    r"^\s*(\d+(?:\.\d+){1,5})[.)]?\s+(.{2,})$"
)

# Masalan: 1-BOB, 2-БОБ, I BOB
CHAPTER_PATTERN = re.compile(
    r"^\s*(\d+|[IVXLC]+)\s*[-.]?\s*(?:BOB|БOБ|БOБИ)\b",
    re.IGNORECASE
)


def extract_text(data: dict[str, Any]) -> str:
    """JSON ichidan barcha sahifalar matnini yig‘adi."""

    pages = data.get("pages", [])
    collected_text = []

    if isinstance(pages, list):
        for page in pages:
            if isinstance(page, dict):
                text = page.get("text", "")
                if text:
                    collected_text.append(str(text))
            elif isinstance(page, str):
                collected_text.append(page)

    # Ayrim JSON formatlarida umumiy text maydoni bo‘lishi mumkin.
    if not collected_text and isinstance(data.get("text"), str):
        collected_text.append(data["text"])

    return "\n".join(collected_text)


def extract_document_code(text: str) -> str | None:
    match = DOCUMENT_CODE_PATTERN.search(text[:15000])
    if match:
        return re.sub(r"\s+", " ", match.group(0)).strip()
    return None


def extract_year(text: str) -> int | None:
    matches = YEAR_PATTERN.findall(text[:15000])

    if not matches:
        return None

    # Hujjatning bosh qismida uchragan birinchi yil nomzod sifatida olinadi.
    return int(matches[0])


def extract_title(text: str) -> str | None:
    """
    Hujjatning dastlabki satrlaridan nomzod sarlavhani topadi.
    Bu avtomatik taxmin, yakuniy tasdiq emas.
    """

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
    ]

    lines = [line for line in lines[:50] if len(line) >= 5]

    for line in lines:
        upper = line.upper()

        if any(word in upper for word in [
            "SHNQ", "SHNK", "QMQ", "KMK", "ШНҚ", "ШНК", "ҚМҚ"
        ]):
            continue

        if YEAR_PATTERN.fullmatch(line):
            continue

        if len(line) > 180:
            continue

        # Sarlavha sifatida mos kelishi mumkin bo‘lgan satr.
        if len(line.split()) >= 2:
            return line

    return None


def extract_structure(text: str) -> dict[str, list]:
    """Bob va band raqamlarini matndan ajratadi."""

    chapters = []
    clauses = []

    for line in text.splitlines():
        clean_line = re.sub(r"\s+", " ", line).strip()

        if not clean_line:
            continue

        chapter_match = CHAPTER_PATTERN.match(clean_line)
        if chapter_match:
            chapters.append({
                "number": chapter_match.group(1),
                "heading": clean_line
            })

        clause_match = CLAUSE_PATTERN.match(clean_line)
        if clause_match:
            clauses.append({
                "number": clause_match.group(1),
                "text": clause_match.group(2)[:300]
            })

    # Takroriy bandlarni olib tashlash
    unique_clauses = []
    seen = set()

    for clause in clauses:
        key = (clause["number"], clause["text"])
        if key not in seen:
            seen.add(key)
            unique_clauses.append(clause)

    return {
        "chapters": chapters,
        "clauses": unique_clauses
    }


def process_document(file_path: Path) -> dict[str, Any]:
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    text = extract_text(data)

    document_code = extract_document_code(text)
    year = extract_year(text)
    title = extract_title(text)
    structure = extract_structure(text)

    missing_fields = []

    if not document_code:
        missing_fields.append("document_code")

    if not title:
        missing_fields.append("title")

    if not year:
        missing_fields.append("year")

    result = {
        "document_id": data.get("document_id", file_path.stem),
        "source_file": file_path.name,
        "document_code": document_code,
        "title": title,
        "year": year,
        "structure": structure,
        "statistics": {
            "total_characters": len(text),
            "chapters_found": len(structure["chapters"]),
            "clauses_found": len(structure["clauses"])
        },
        "review": {
            "needs_review": bool(missing_fields),
            "missing_fields": missing_fields,
            "extraction_method": "regex_heuristics"
        },
        "extracted_at": datetime.now().isoformat(timespec="seconds")
    }

    return result


def main():
    files = sorted(INPUT_DIR.glob("*.json"))

    if not files:
        logger.warning("Cleaned papkasida JSON fayllar topilmadi: %s", INPUT_DIR)
        return

    success_count = 0
    failed_count = 0

    logger.info("Topilgan hujjatlar: %s", len(files))

    for file_path in files:
        try:
            metadata = process_document(file_path)

            output_path = OUTPUT_DIR / file_path.name

            with output_path.open("w", encoding="utf-8") as file:
                json.dump(
                    metadata,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            success_count += 1

            logger.info(
                "Tayyor: %s | Kod: %s | Bandlar: %s | Tekshirish: %s",
                file_path.name,
                metadata["document_code"],
                metadata["statistics"]["clauses_found"],
                metadata["review"]["needs_review"]
            )

        except Exception as error:
            failed_count += 1
            logger.exception(
                "Xatolik: %s | %s",
                file_path.name,
                error
            )

    logger.info("=" * 50)
    logger.info("Jami: %s", len(files))
    logger.info("Muvaffaqiyatli: %s", success_count)
    logger.info("Xatolik: %s", failed_count)
    logger.info("Natijalar: %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
