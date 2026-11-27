import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from sentence_transformers import CrossEncoder, SentenceTransformer
from supabase import create_client

from generate import generate_answer
from graph import search
from search import EMBEDDING_MODEL, RERANKER_MODEL
from semantic_cache import SemanticCache

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="PDF RAG Demo", page_icon="📄")


@st.cache_resource  # streamlit reruns this whole file on every click - don't want
# to reload the models and reconnect to supabase each time someone searches
def load_clients():
    supabase = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"]
    )
    model = SentenceTransformer(EMBEDDING_MODEL)
    reranker = CrossEncoder(RERANKER_MODEL)
    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return supabase, model, reranker, gemini_client


st.title("📄 PDF RAG Demo")
st.caption("Ask a question about the document; the 5 best chunks are retrieved via hybrid keyword + embedding search.")

supabase, model, reranker, gemini_client = load_clients()

# the cache has to survive across reruns (streamlit reruns this whole script
# on every interaction) but not across browser sessions, so session_state it is
if "semantic_cache" not in st.session_state:
    st.session_state.semantic_cache = SemanticCache()

with st.sidebar:
    use_reranker = st.checkbox(
        "Rerank results",
        value=True,
        help="Pull 20 candidates via hybrid search, then use a cross-encoder "
             "to re-score and keep the best 5. Slower, more accurate.",
    )
    use_cache = st.checkbox(
        "Semantic cache",
        value=True,
        help="Reuse results for questions that mean roughly the same thing "
             "as one already asked this session, even if worded differently.",
    )
    st.caption(f"{len(st.session_state.semantic_cache)} question(s) cached this session")
    with st.expander("How this works"):
        st.markdown(
            "1. **Hybrid search**: keyword + embedding search in Supabase, merged by rank.\n"
            "2. **Rerank** (optional): a cross-encoder re-scores 20 candidates, keeps the best 5.\n"
            "3. **Retry**: weak matches get the question rewritten by Gemini and searched once more.\n"
            "4. **Cache**: a question that means the same as an earlier one reuses its results.\n"
            "5. **Generate answer**: Gemini answers using only the retrieved chunks.\n\n"
            "Embeddings and reranking run locally; Gemini is only called for rewrites and answers."
        )

question = st.text_input("Question", placeholder="What is retrieval-augmented generation?")

if st.button("Search", type="primary") and question:
    cache = st.session_state.semantic_cache if use_cache else None

    start = time.perf_counter()
    with st.spinner("Searching..."):
        result = search(
            supabase, model, question,
            reranker=reranker if use_reranker else None,
            cache=cache,
            gemini_client=gemini_client,
        )
    # keep it in session_state so the answer button's rerun still has the chunks
    st.session_state.last_search = {"result": result, "elapsed": time.perf_counter() - start, "answer": None}

if "last_search" in st.session_state:
    last = st.session_state.last_search
    result, elapsed = last["result"], last["elapsed"]
    chunks = result["chunks"]

    if result["cache_hit"]:
        st.info(f"⚡ Served from cache (matched: \"{result['cache_match']}\") in {elapsed:.2f}s")
    else:
        st.caption(f"Searched in {elapsed:.2f}s")

    if result["attempt"] > 0:
        st.caption(f"Original question got no good matches, retried as: \"{result['question']}\"")

    if result["low_confidence"]:
        st.warning("Low-confidence match — the closest chunks may not actually answer this.")

    if not chunks:
        st.warning("No matching chunks found.")
    elif st.button("Generate answer"):
        with st.spinner("Asking Gemini..."):
            # original question, not the rewritten one - that's what the user asked
            last["answer"] = generate_answer(gemini_client, result["original_question"], chunks)

    if last["answer"]:
        with st.container(border=True):
            st.markdown("**Answer**")
            st.write(last["answer"])

    for rank, chunk in enumerate(chunks, start=1):
        with st.container(border=True):
            st.markdown(
                f"**#{rank}** · similarity `{chunk['similarity']:.4f}` · "
                f"pages {chunk['page_start']}–{chunk['page_end']}"
            )
            st.write(chunk["content"])
