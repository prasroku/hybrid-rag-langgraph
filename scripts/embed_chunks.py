import os
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DOCUMENT_ID = os.environ["DOCUMENT_ID"]
# used to call Gemini's embedding API here but ate through the free quota in
# like 4 requests - this runs locally, no key, no rate limit, good enough
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
BATCH_SIZE = 50


def main():
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SECRET_KEY"]

    supabase = create_client(url, key)
    model = SentenceTransformer(EMBEDDING_MODEL)

    # only grab chunks without an embedding yet - means this script can just
    # be re-run if it dies partway through instead of starting over
    result = (
        supabase.table("chunks")
        .select("id, content")
        .eq("document_id", DOCUMENT_ID)
        .is_("embedding", "null")
        .execute()
    )
    rows = result.data

    if not rows:
        print("No chunks need embedding.")
        return

    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i:i + BATCH_SIZE]
        embeddings = model.encode([r["content"] for r in batch]).tolist()

        for row, embedding in zip(batch, embeddings):
            supabase.table("chunks").update(
                {"embedding": embedding}
            ).eq("id", row["id"]).execute()

        print(f"Embedded {min(i + BATCH_SIZE, len(rows))}/{len(rows)} chunks")

    print("Done.")


if __name__ == "__main__":
    main()
