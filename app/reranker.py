from functools import lru_cache
from nltk import chunk
from sentence_transformers import CrossEncoder
from app.config import RERANKER_MODEL, FINAL_TOP_K

@lru_cache(maxsize=1) # prevents repeatedly loading the model
def get_reranker_model():
    """Load and cache the cross-encoder model."""
    
    return CrossEncoder(
        RERANKER_MODEL,
        device = "cpu"
    )

def rerank_chunks(
        query : str,
        chunks : list[dict],
        top_k : int = FINAL_TOP_K,
) -> list[dict]:
    """Rerank retrived passages using query-passage relevance."""

    if not query.strip():
        raise ValueError("Query canno tbe empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not chunks:
        return []

    reranker = get_reranker_model()

    # pair each passage with original query
    pairs = [
        [query, chunk["text"]]
        for chunk in chunks
    ]

    # predict relevance scores
    scores = reranker.predict(
        pairs,
        batch_size = 8,
        show_progress_bar = False,
    )

    reranked = []

    for chunk, score in zip(chunks, scores, strict = True):
        result = chunk.copy()
        result["rerank_score"] = float(score)
        reranked.append(result)

    # highest relevance first 
    reranked.sort(
        key = lambda x: x["rerank_score"],
        reverse = True
    )

    return reranked[:top_k]