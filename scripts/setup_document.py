import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DOCUMENT_ID = os.environ["DOCUMENT_ID"]
PDF_PATH = BASE_DIR / os.environ["PDF_PATH"]
BUCKET_NAME = "pdfs"


def ensure_bucket(supabase):
    buckets = {b.name for b in supabase.storage.list_buckets()}
    if BUCKET_NAME not in buckets:
        supabase.storage.create_bucket(BUCKET_NAME, options={"public": False})
        print(f"Created bucket: {BUCKET_NAME}")


def main():
    supabase = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"]
    )

    ensure_bucket(supabase)

    storage_path = PDF_PATH.name
    pdf_bytes = PDF_PATH.read_bytes()

    # upsert=true so re-running this doesn't blow up if the file's already there
    supabase.storage.from_(BUCKET_NAME).upload(
        storage_path,
        pdf_bytes,
        {"content-type": "application/pdf", "upsert": "true"},
    )
    print(f"Uploaded {len(pdf_bytes):,} bytes to {BUCKET_NAME}/{storage_path}")

    # upsert here too - we lost this row once already (long story) so this
    # script needs to be safe to just run again from scratch
    supabase.table("documents").upsert({
        "id": DOCUMENT_ID,
        "name": PDF_PATH.name,
        "storage_bucket": BUCKET_NAME,
        "storage_path": storage_path,
    }).execute()
    print(f"Upserted documents row: {DOCUMENT_ID}")


if __name__ == "__main__":
    main()
