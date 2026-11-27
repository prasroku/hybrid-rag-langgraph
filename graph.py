from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from query_rewrite import rewrite_query
from search import CANDIDATE_COUNT, MATCH_COUNT, rerank

LOW_CONFIDENCE_THRESHOLD = 0.3
MAX_RETRIES = 1


class SearchState(TypedDict):
    question: str
    original_question: str
    query_embedding: Optional[list]
    chunks: list
    attempt: int
    use_reranker: bool
    cache: Optional[object]
    cache_hit: bool
    cache_match: Optional[str]
    low_confidence: bool


def build_graph(supabase, embed_model, reranker=None, gemini_client=None):
    def embed(state):
        embedding = embed_model.encode([state["question"]]).tolist()[0]
        return {"query_embedding": embedding}

    def cache_lookup(state):
        cache = state["cache"]
        if cache is None:
            return {"cache_hit": False}

        cached = cache.get(state["query_embedding"])
        if cached is None:
            return {"cache_hit": False}

        return {"chunks": cached, "cache_hit": True, "cache_match": cache.last_match}

    def retrieve(state):
        match_count = CANDIDATE_COUNT if (reranker and state["use_reranker"]) else MATCH_COUNT
        result = supabase.rpc(
            "hybrid_match_chunks",
            {
                "query_text": state["question"],
                "query_embedding": state["query_embedding"],
                "match_count": match_count,
            },
        ).execute()
        return {"chunks": result.data}

    def rerank_node(state):
        return {"chunks": rerank(reranker, state["question"], state["chunks"])}

    def evaluate(state):
        chunks = state["chunks"]
        # with hybrid search the top chunk can be a strong keyword hit with a
        # weak cosine score, so look at the best similarity anywhere in the list
        best_similarity = max((c["similarity"] for c in chunks), default=0.0)
        return {"low_confidence": best_similarity < LOW_CONFIDENCE_THRESHOLD}

    def rewrite(state):
        rewritten = rewrite_query(gemini_client, state["original_question"])
        return {"question": rewritten, "attempt": state["attempt"] + 1}

    def store(state):
        cache = state["cache"]
        if cache is not None and not state["cache_hit"]:
            cache.set(state["query_embedding"], state["original_question"], state["chunks"])
        return {}

    def route_after_cache(state):
        return "done" if state["cache_hit"] else "retrieve"

    def route_after_retrieve(state):
        return "rerank" if (reranker and state["use_reranker"]) else "evaluate"

    def route_after_evaluate(state):
        needs_retry = not state["chunks"] or state["low_confidence"]
        can_retry = gemini_client is not None and state["attempt"] < MAX_RETRIES
        return "rewrite" if (needs_retry and can_retry) else "store"

    graph = StateGraph(SearchState)
    graph.add_node("embed", embed)
    graph.add_node("cache_lookup", cache_lookup)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rerank", rerank_node)
    graph.add_node("evaluate", evaluate)
    graph.add_node("rewrite", rewrite)
    graph.add_node("store", store)

    graph.add_edge(START, "embed")
    graph.add_edge("embed", "cache_lookup")
    graph.add_conditional_edges("cache_lookup", route_after_cache, {"done": END, "retrieve": "retrieve"})
    graph.add_conditional_edges("retrieve", route_after_retrieve, {"rerank": "rerank", "evaluate": "evaluate"})
    graph.add_edge("rerank", "evaluate")
    graph.add_conditional_edges("evaluate", route_after_evaluate, {"rewrite": "rewrite", "store": "store"})
    graph.add_edge("rewrite", "embed")
    graph.add_edge("store", END)

    return graph.compile()


def search(supabase, embed_model, question, reranker=None, cache=None, gemini_client=None):
    app = build_graph(supabase, embed_model, reranker, gemini_client)
    return app.invoke(
        {
            "question": question,
            "original_question": question,
            "attempt": 0,
            "use_reranker": reranker is not None,
            "cache": cache,
            "chunks": [],
            "cache_hit": False,
            "cache_match": None,
            "low_confidence": False,
        }
    )
