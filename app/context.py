from app.chunking import count_tokens
from app.config import CONTEXT_WINDOW, MAX_CONTEXT_TOKENS

def build_context(
        selected_chunks: list[dict],
        resources: dict,
        window: int = CONTEXT_WINDOW,
        max_tokens: int = MAX_CONTEXT_TOKENS,
) -> list[dict]:
    """Build deduplicated evidence within token budget."""

    if window < 0:
        raise ValueError("window must be positive")

    if max_tokens <= 0:
        raise ValueError("Token budget must be positive")

    if not selected_chunks:
        return []

    context = []
    seen = set()
    used_tokens = 0

    def add_chunk(chunk, document_id):

        nonlocal used_tokens

        key = (document_id, chunk["chunk_id"])

        if key in seen:
            return 

        token_count = count_tokens(chunk["text"])

        if used_tokens + token_count > max_tokens:
            return

        result = chunk.copy()
        result["document_id"] = document_id

        context.append(result)
        seen.add(key)

        used_tokens += token_count

    # first preserve the MMR-selected evidence
    for chunk in selected_chunks:
        add_chunk(chunk, chunk["document_id"])

    # then add the surrounding evidence
    for chunk in selected_chunks:

        document_id = chunk["document_id"]
        all_chunks = resources[document_id]["chunks"]

        parent_id = chunk["parent_id"]
        position = chunk["chunk_number"]

        neighbours = [
            item for item in all_chunks
            if item["parent_id"] == parent_id
            and 0 < abs(item["chunk_number"] - position) <= window
        ]

        neighbours.sort(
            key = lambda item: abs(item["chunk_number"] - position
            )
        )

        for neighbour in neighbours:
            add_chunk(neighbour, document_id)

    return context