
import json
import logging
import re
import unicodedata
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "indexing" /
    "01_DOCUMENTS" / "processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "indexing" /
    "01_DOCUMENTS" / "cleaned"
)

# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("DOCUMENT_CLEANER")


# ==========================================
# TEXT CLEANER
# ==========================================

class DocumentCleaner:

    def __init__(self):
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Normalize Unicode characters."""

        return unicodedata.normalize("NFC", text)

    @staticmethod
    def remove_control_characters(text: str) -> str:
        """Remove unwanted control characters."""

        return "".join(
            char for char in text
            if char in "\n\t" or unicodedata.category(char) != "Cc"
        )

    @staticmethod
    def clean_whitespace(text: str) -> str:
        """Normalize spaces and line breaks."""

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = text.replace("\xa0", " ")

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    @staticmethod
    def clean_pdf_artifacts(text: str) -> str:
        """
        Remove common PDF extraction artifacts.
        Preserve technical symbols and construction values.
        """

        # Remove null bytes and replacement characters
        text = text.replace("\x00", "")
        text = text.replace("\ufffd", "")

        # Fix common hyphenation across line breaks
        text = re.sub(
            r"(?<=[A-Za-zА-Яа-яЎўҚқҒғҲҳ])-\s*\n\s*(?=[A-Za-zА-Яа-яЎўҚқҒғҲҳ])",
            "",
            text
        )

        # Normalize dash characters
        text = re.sub(r"[‐‑‒–—]", "-", text)

        # Normalize quotation marks
        text = text.replace("“", '"').replace("”", '"')
        text = text.replace("‘", "'").replace("’", "'")

        return text

    @staticmethod
    def normalize_line_spacing(text: str) -> str:
        """Remove unnecessary line breaks."""

        lines = [line.strip() for line in text.splitlines()]

        cleaned_lines = []

        for line in lines:
            if not line:
                if cleaned_lines and cleaned_lines[-1] != "":
                    cleaned_lines.append("")
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines).strip()

    def clean_text(self, text: str) -> str:
        """Run all cleaning operations."""

        if not isinstance(text, str):
            return ""

        text = self.normalize_unicode(text)
        text = self.remove_control_characters(text)
        text = self.clean_pdf_artifacts(text)
        text = self.clean_whitespace(text)
        text = self.normalize_line_spacing(text)

        return text

    # ======================================
    # DOCUMENT PROCESSING
    # ======================================

    def clean_document(self, document: dict) -> dict:

        cleaned_pages = []

        for page in document.get("pages", []):

            original_text = page.get("text", "")

            cleaned_text = self.clean_text(original_text)

            cleaned_pages.append({
                **page,
                "original_character_count": len(original_text),
                "text": cleaned_text,
                "cleaned_character_count": len(cleaned_text),
                "is_empty": len(cleaned_text) == 0
            })

        result = {
            **document,
            "pages": cleaned_pages,
            "cleaning": {
                "status": "completed",
                "total_pages": len(cleaned_pages),
                "empty_pages": sum(
                    page["is_empty"] for page in cleaned_pages
                ),
                "total_characters": sum(
                    page["cleaned_character_count"]
                    for page in cleaned_pages
                )
            }
        }

        return result

    # ======================================
    # JSON FILE PROCESSING
    # ======================================

    def process_file(self, input_file: Path):

        logger.info("Cleaning: %s", input_file.name)

        with open(input_file, "r", encoding="utf-8") as file:
            document = json.load(file)

        cleaned_document = self.clean_document(document)

        output_file = OUTPUT_DIR / input_file.name

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(
                cleaned_document,
                file,
                ensure_ascii=False,
                indent=4
            )

        logger.info(
            "Saved: %s | Pages: %s | Empty pages: %s",
            output_file.name,
            cleaned_document["cleaning"]["total_pages"],
            cleaned_document["cleaning"]["empty_pages"]
        )

    # ======================================
    # PROCESS ALL DOCUMENTS
    # ======================================

    def process_all(self):

        json_files = sorted(INPUT_DIR.glob("*.json"))

        if not json_files:
            logger.warning("No JSON files found in %s", INPUT_DIR)
            return

        successful = 0
        failed = 0

        logger.info("Total documents: %s", len(json_files))

        for input_file in json_files:

            try:
                self.process_file(input_file)
                successful += 1

            except Exception:
                logger.exception(
                    "Failed to clean: %s",
                    input_file.name
                )
                failed += 1

        logger.info("=" * 50)
        logger.info("CLEANING COMPLETED")
        logger.info("Successful: %s", successful)
        logger.info("Failed: %s", failed)
        logger.info("=" * 50)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    cleaner = DocumentCleaner()
    cleaner.process_all()
