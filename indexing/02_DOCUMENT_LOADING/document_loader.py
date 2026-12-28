
import argparse
import hashlib
import json
import logging
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "processed"
METADATA_DIR = PROJECT_ROOT / "indexing" / "01_DOCUMENTS" / "metadata"

# Windows: Tesseract PATH ichida bo'lishi kerak.
TESSERACT_AVAILABLE = shutil.which("tesseract") is not None


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("HOUSES_RAG")


# ==========================================
# DOCUMENT LOADER
# ==========================================

class DocumentLoader:

    def __init__(self, ocr_enabled=False, ocr_language="eng+rus"):
        self.ocr_enabled = ocr_enabled
        self.ocr_language = ocr_language

        RAW_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        METADATA_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def calculate_hash(file_path):
        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(block)

        return sha256.hexdigest()

    @staticmethod
    def clean_text(text):
        text = text.replace("\x00", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def extract_ocr(image, language):
        return pytesseract.image_to_string(
            image,
            lang=language
        )

    def load_pdf(self, pdf_path):

        logger.info("Loading document: %s", pdf_path.name)

        document = fitz.open(pdf_path)

        document_id = self.calculate_hash(pdf_path)

        pages = []
        total_text_chars = 0
        ocr_pages = 0

        for page_index, page in enumerate(document):

            page_number = page_index + 1

            # 1. Extract normal PDF text
            text = page.get_text("text")
            text = self.clean_text(text)

            extraction_method = "text"

            # 2. Detect scanned or nearly empty pages
            needs_ocr = len(text) < 30

            if needs_ocr:
                extraction_method = "ocr_required"

                # 3. OCR if explicitly enabled
                if self.ocr_enabled and TESSERACT_AVAILABLE:
                    try:
                        pix = page.get_pixmap(
                            matrix=fitz.Matrix(2, 2),
                            alpha=False
                        )

                        image = Image.frombytes(
                            "RGB",
                            [pix.width, pix.height],
                            pix.samples
                        )

                        text = self.extract_ocr(
                            image,
                            self.ocr_language
                        )

                        text = self.clean_text(text)

                        if text:
                            extraction_method = "ocr"
                            ocr_pages += 1
                        else:
                            extraction_method = "ocr_empty"

                    except Exception as error:
                        logger.warning(
                            "OCR failed on page %s: %s",
                            page_number,
                            error
                        )
                        extraction_method = "ocr_failed"

                elif self.ocr_enabled and not TESSERACT_AVAILABLE:
                    extraction_method = "tesseract_not_installed"

            total_text_chars += len(text)

            pages.append({
                "page_number": page_number,
                "text": text,
                "character_count": len(text),
                "extraction_method": extraction_method,
                "needs_ocr": needs_ocr
            })

            logger.info(
                "Page %s/%s | Characters: %s | Method: %s",
                page_number,
                len(document),
                len(text),
                extraction_method
            )

        document.close()

        result = {
            "document_id": document_id,
            "document_name": pdf_path.stem,
            "file_name": pdf_path.name,
            "file_type": "PDF",
            "file_path": str(pdf_path),
            "page_count": len(pages),
            "total_characters": total_text_chars,
            "ocr_pages": ocr_pages,
            "source": "TMSITI",
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "pages": pages
        }

        return result

    def save_document(self, document):

        output_file = (
            PROCESSED_DIR /
            f"{document['document_name']}.json"
        )

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(
                document,
                file,
                ensure_ascii=False,
                indent=4
            )

        logger.info("Saved: %s", output_file.name)

        metadata = {
            key: document[key]
            for key in [
                "document_id",
                "document_name",
                "file_name",
                "file_type",
                "page_count",
                "total_characters",
                "ocr_pages",
                "source",
                "processed_at"
            ]
        }

        metadata_file = (
            METADATA_DIR /
            f"{document['document_name']}.json"
        )

        with open(metadata_file, "w", encoding="utf-8") as file:
            json.dump(
                metadata,
                file,
                ensure_ascii=False,
                indent=4
            )

    def load_all_documents(self):

        pdf_files = sorted(RAW_DIR.glob("*.pdf"))

        if not pdf_files:
            logger.warning(
                "No PDF files found in: %s",
                RAW_DIR
            )
            return

        logger.info("Total PDF documents found: %s", len(pdf_files))

        successful = 0
        failed = 0

        for pdf_path in pdf_files:

            try:
                document = self.load_pdf(pdf_path)
                self.save_document(document)
                successful += 1

            except Exception:
                logger.exception(
                    "Failed to process: %s",
                    pdf_path.name
                )
                failed += 1

        logger.info("=" * 50)
        logger.info("DOCUMENT LOADING COMPLETED")
        logger.info("Successful: %s", successful)
        logger.info("Failed: %s", failed)
        logger.info("=" * 50)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="HOUSES_RAG PDF Document Loader"
    )

    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable OCR for scanned PDF pages"
    )

    parser.add_argument(
        "--ocr-language",
        default="eng+rus",
        help="Tesseract languages, e.g. eng+rus"
    )

    args = parser.parse_args()

    loader = DocumentLoader(
        ocr_enabled=args.ocr,
        ocr_language=args.ocr_language
    )

    loader.load_all_documents()
