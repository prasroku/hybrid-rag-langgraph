# quick and dirty - just enough to eyeball what's actually in the db without
# opening the Supabase dashboard every time

import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def main():
    supabase = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"]
    )

    docs = supabase.table("documents").select("id, name").execute().data
    print(f"documents: {len(docs)} row(s)")
    for d in docs:
        print(f"  - {d['id']}  {d['name']}")

    chunks = (
        supabase.table("chunks")
        .select("id, chunk_index, page_start, page_end, embedding")
        .order("chunk_index")
        .execute()
        .data
    )
    with_embedding = sum(1 for c in chunks if c["embedding"] is not None)
    print(f"\nchunks: {len(chunks)} row(s), {with_embedding} with embeddings")

    print("\nFirst 3 chunks:")
    for c in chunks[:3]:
        has_emb = "yes" if c["embedding"] is not None else "no"
        print(f"  #{c['chunk_index']} pages {c['page_start']}-{c['page_end']} "
              f"embedding={has_emb}")


if __name__ == "__main__":
    main()
