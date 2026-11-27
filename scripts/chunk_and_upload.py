import json
import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PAGES_PATH = BASE_DIR / "data" / "pages.json"
DOCUMENT_ID = os.environ["DOCUMENT_ID"]

# 300 words is roughly the sweet spot people recommend for this kind of thing -
# big enough to hold a full thought, small enough the embedding doesn't get mushy.
# 50 word overlap so we don't lose a sentence that straddles a chunk boundary.
CHUNK_WORDS = 300
OVERLAP_WORDS = 50


def build_chunks(pages):
    # flatten everything into one big (word, page_number) list first so chunks
    # can span across page breaks instead of awkwardly cutting off per-page
    words = []
    for page in pages:
        words.extend((word, page["page_number"]) for word in page["content"].split())
    chunks = []
    start = 0
    step = CHUNK_WORDS - OVERLAP_WORDS

    while start < len(words):
        window = words[start:start + CHUNK_WORDS]
        if not window:
            break

        chunks.append({
            "document_id": DOCUMENT_ID,
            "chunk_index": len(chunks),
            # page_start/page_end might be the same page or span a couple,
            # just depends on where the word window happened to land
            "page_start": window[0][1],
            "page_end": window[-1][1],
            "content": " ".join(w for w, _ in window),
        })

        if start + CHUNK_WORDS >= len(words):
            break
        start += step

    return chunks


def main():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")

    if not url or not key:
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_SECRET_KEY in .env.")

    if not PAGES_PATH.is_file():
        print(f"pages.json not found: {PAGES_PATH}")
        return

    pages = json.loads(PAGES_PATH.read_text(encoding="utf-8"))
    chunks = build_chunks(pages)

    supabase = create_client(url, key)

    # wipe old chunks for this doc first - otherwise re-running this after
    # changing CHUNK_WORDS/OVERLAP_WORDS just piles duplicate chunks on top
    supabase.table("chunks").delete().eq("document_id", DOCUMENT_ID).execute()

    # batching the insert, 200 at a time - no real limit forcing this, just
    # didn't want to find out the hard way what happens with a 10k-row insert
    batch_size = 200
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        supabase.table("chunks").insert(batch).execute()

    print(f"Uploaded {len(chunks)} chunks for document {DOCUMENT_ID}")


if __name__ == "__main__":
    main()
