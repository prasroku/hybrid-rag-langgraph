import json
import os
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

PDF_PATH = BASE_DIR / os.environ["PDF_PATH"]

OUTPUT_PATH = BASE_DIR / "data" / "pages.json"

DOCUMENT_ID = os.environ["DOCUMENT_ID"]


def main():
    if not PDF_PATH.is_file():
        print(f"PDF not found: {PDF_PATH}")
        return

    reader = PdfReader(PDF_PATH)

    pages = []
    empty_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        # extract_text() returns None on some pages instead of "" (usually
        # scanned/image-only pages pypdf can't do anything with)
        text = (page.extract_text() or "").strip()

        pages.append({
            "document_id": DOCUMENT_ID,
            "page_number": page_number,
            "content": text,
        })

        if not text:
            # worth flagging these - if a bunch of pages come back empty
            # it probably means the PDF is scanned and needs OCR, not just extraction
            empty_pages.append(page_number)

    OUTPUT_PATH.write_text(
        json.dumps(pages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved {len(pages)} pages to: {OUTPUT_PATH}")
    print(f"Pages with no extracted text: {empty_pages or 'None'}")


if __name__ == "__main__":
    main()