# just a smoke test really - confirms the documents row and the storage
# upload actually line up by pulling the PDF back down

import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DOCUMENT_ID = os.environ["DOCUMENT_ID"]


def main():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")

    if not url or not key:
        raise RuntimeError(
            "Set SUPABASE_URL and SUPABASE_SECRET_KEY in .env."
        )

    supabase = create_client(url, key)

    # Read the document record we created earlier.
    result = (
        supabase.table("documents")
        .select("id, name, storage_bucket, storage_path")
        .eq("id", DOCUMENT_ID)
        .single()
        .execute()
    )

    document = result.data
    print(f"Found document: {document['name']}")

    # Download the actual PDF from Supabase Storage.
    pdf_bytes = (
        supabase.storage
        .from_(document["storage_bucket"])
        .download(document["storage_path"])
    )

    download_dir = BASE_DIR / "data" / "downloads"
    download_dir.mkdir(exist_ok=True)

    output_path = download_dir / Path(
        document["storage_path"]
    ).name

    output_path.write_bytes(pdf_bytes)

    print(f"Downloaded {len(pdf_bytes):,} bytes")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()