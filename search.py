import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MATCH_COUNT = 5
# pull more candidates than we need when reranking - vector search is a cheap
# first pass, the reranker is what actually picks the best 5 out of those
CANDIDATE_COUNT = 20


def rerank(reranker, question, chunks, top_n=MATCH_COUNT):
    if not chunks:
        return chunks

    pairs = [(question, c["content"]) for c in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in ranked[:top_n]]


def search(supabase, model, question, reranker=None, cache=None):
    query_embedding = model.encode([question]).tolist()[0]

    if cache is not None:
        cached = cache.get(query_embedding)
        if cached is not None:
            return cached

    # grab extra candidates when we're going to rerank anyway, otherwise
    # just ask for the final count directly
    match_count = CANDIDATE_COUNT if reranker else MATCH_COUNT

    # hybrid_match_chunks runs keyword (full-text) and vector (pgvector) search
    # in Postgres and fuses the two rankings - see sql/hybrid_search.sql
    result = supabase.rpc(
        "hybrid_match_chunks",
        {"query_text": question, "query_embedding": query_embedding, "match_count": match_count},
    ).execute()

    chunks = result.data

    if reranker:
        chunks = rerank(reranker, question, chunks)

    if cache is not None:
        cache.set(query_embedding, question, chunks)

    return chunks


def main():
    # without this, Windows' default console encoding chokes on smart quotes/
    # em dashes/arrows that show up in the extracted PDF text
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    question = " ".join(sys.argv[1:]) or "What is retrieval-augmented generation?"

    supabase = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"]
    )
    model = SentenceTransformer(EMBEDDING_MODEL)

    chunks = search(supabase, model, question)

    print(f"Question: {question}\n")
    for rank, chunk in enumerate(chunks, start=1):
        print(f"--- #{rank} (similarity={chunk['similarity']:.4f}, "
              f"pages {chunk['page_start']}-{chunk['page_end']}) ---")
        print(chunk["content"])
        print()


if __name__ == "__main__":
    main()
