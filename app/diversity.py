import numpy as np

from app.config import MMR_LAMBDA, FINAL_TOP_K

def select_diverse_chunks(
        chunks: list[dict],
        resources: dict,
        top_k: int = FINAL_TOP_K,
        lambda_param: float = MMR_LAMBDA,
) -> list[dict]:
    """Select relevant and diverse evidence using MMR."""

    if not 0 <= lambda_param <= 1:
        raise ValueError("lambda must be between 0 and 1")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not chunks: 
        return []

    # retrive existings embeddings from FAISS 
    embeddings = np.stack([
        resources[chunk["document_id"]]["index"].reconstruct(
            int(chunk["chunk_id"])
        )
        for chunk in chunks
    ])

    # extract cross-encoder relevence scores
    relevance = np.array(
        [chunk["rerank_score"] for chunk in chunks],
        dtype = np.float32
    )

    # min-max normalization
    score_range = np.ptp(relevance)

    if score_range > 0:
        relevance = (
            relevance - np.min(relevance)
        ) / score_range
    else:
        relevance = np.ones_like(relevance)

    # embeddings were normalized during indexing
    similarity = embeddings @ embeddings.T

    # select the most relevant passage first
    selected = [int(np.argmax(relevance))]

    remaining = [
        i for i in range(len(chunks))
        if i not in selected
    ]

    while remaining and len(selected) < top_k:

        best_score = -np.inf
        best_index = None

        for i in remaining:

            rebundancy = max(
                similarity[i, j] for j in selected
            )

            mmr_score = (lambda_param * relevance[i] - (1 - lambda_param) * rebundancy)

            if mmr_score > best_score:
                best_score = mmr_score
                best_index = i

        selected.append(best_index)
        remaining.remove(best_index)

    return [chunks[i] for i in selected]