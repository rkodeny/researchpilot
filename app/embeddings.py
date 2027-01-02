import faiss 
import numpy as np
import re 
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from app.config import MODEL_NAME, RERANK_CANDIDATES, FINAL_TOP_K
from app.chunking import chunk_pages
from app.ingestion import extract_text_from_pdf 
from app.generation import generate_answer
from app.vector_store import get_document_id, save_vector_store, load_vector_store
from app.reranker import rerank_chunks
from app.diversity import select_diverse_chunks
from app.context import build_context

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# after chunks are made vector index embeddings are made that are mathematical representation of the text
# it improves efficency and reuseablity.

# we are using 2 types of searching algorithms here:
# Technique                 	Purpose
# FAISS semantic search	- Finds passages with similar meaning
# BM25 keyword search	- Finds exact terminology and technical keywords
def build_vector_index(
        chunks : list[dict],
        model : SentenceTransformer,
):
    """Embed the text chunks and build a FAISS vector index."""

    if not chunks:
        raise ValueError("No text chunks were provided.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy = True,
        normalize_embeddings = True,
        show_progress_bar = True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    #Inner product on normalized vectors equals cosine similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index 

def build_bm25_index(chunks: list[dict]):
    """Build a BM25 keyword index for document chunks."""

    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())
    
    corpus = [tokenize(chunk["text"]) for chunk in chunks]

    return BM25Okapi(corpus)

def embed_query(
        query: str,
        model: SentenceTransformer,
) -> np.ndarray:
    """Generate a normalised query embedding once."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    embedding = model.encode(
        [query],
        convert_to_numpy = True,
        normalize_embeddings = True,
    )

    return np.asarray(embedding, dtype = np.float32)

# when index are created now we use them to retrive relevant chunks using both searching algo together 
def search_chunks(
        query : str,
        chunks : list[dict],
        index,
        bm25,
        query_embedding: np.ndarray,
        top_k : int = 10,
) -> list[dict]:
    """Retrieve chunks using hybrid FAISS and BM25 search."""

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if not chunks:
        return []

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    candidate_k = min(top_k * 3, len(chunks))
    semantic_scores, semantic_indices = index.search(query_embedding, candidate_k)

    query_tokens = re.findall(r"\b\w+\b", query.lower())
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_indices = np.argsort(bm25_scores)[::-1]
    bm25_indices = [
        idx for idx in bm25_indices
        if bm25_scores[idx] > 0
    ][:candidate_k]

    # Combine rankings using Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    semantic_score_map = {}
    bm25_score_map = {}

    for rank, (score, idx) in enumerate(
        zip(semantic_scores[0], semantic_indices[0]), start=1
    ):
        if idx < 0:
            continue

        idx = int(idx)
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 0.7 / (60 + rank)
        semantic_score_map[idx] = float(score)

    for rank, idx in enumerate(bm25_indices, start=1):
        idx = int(idx)
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1.3 / (60 + rank)
        bm25_score_map[idx] = float(bm25_scores[idx])

    print("\n--- BM25 Top Results ---")
    for idx in bm25_indices[:4]:
        print(f"Score: {bm25_scores[idx]:.3f} | {chunks[idx]['text'][:150]}")

    print("\n--- Semantic Top Results ---")
    for score, idx in zip(semantic_scores[0][:4], semantic_indices[0][:4]):
        if idx >= 0:
            print(
                f"Score: {score:.3f} | "
                f"{chunks[int(idx)]['text'][:150]}"
            )

    # Return the highest-ranked combined results
    ranked_indices = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse = True,
    )[:top_k]

    results = []

    for idx in ranked_indices:
        result = chunks[idx].copy()
        result["score"] = rrf_scores[idx]
        result["semantic_score"] = semantic_score_map.get(idx)
        result["bm25_score"] = bm25_score_map.get(idx)
        results.append(result)

    return results

def load_search_resources(document_ids: list[str]):
    """Load document search resources once."""
    resources = {}

    for document_id in document_ids:
        index, chunks = load_vector_store(document_id)
        bm25 = build_bm25_index(chunks)

        resources[document_id] = {
            "index": index,
            "chunks": chunks,
            "bm25": bm25,
        }

    return resources

def search_all_documents(
    query: str,
    model: SentenceTransformer,
    resources: dict,
    per_document_k: int = 6,
    final_top_k: int = 12,
) -> list[dict]:
    """Perform hybrid retrieval using a shared query embedding."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not resources:
        raise ValueError("No documents loaded.")

    if per_document_k <= 0 or final_top_k <= 0:
        raise ValueError("Retrieval limits must be positive.")

    # Generate embedding once for all documents
    query_embedding = embed_query(query, model)

    all_results = []

    for document_id, resource in resources.items():

        results = search_chunks(
            query=query,
            chunks=resource["chunks"],
            index=resource["index"],
            bm25=resource["bm25"],
            query_embedding=query_embedding,
            top_k=per_document_k,
        )

        for result in results:
            result["document_id"] = document_id
            all_results.append(result)

    all_results.sort(
        key=lambda result: result["score"],
        reverse=True
    )

    return all_results[:final_top_k]

def process_pdf(pdf_path: str, model: SentenceTransformer):
    """Process a PDF or load its existing vector store."""

    document_id = get_document_id(pdf_path)

    try:
        index, chunks = load_vector_store(document_id)
        print(f"Loading existing index: {pdf_path}")

    except FileNotFoundError:
        pages = extract_text_from_pdf(pdf_path)
        chunks = chunk_pages(pages)

        if not chunks:
            raise ValueError(f"No text could be extracted from {pdf_path}")

        index = build_vector_index(chunks, model)
        save_vector_store(index, chunks, document_id)

    bm25 = build_bm25_index(chunks)

    return {
        "document_id": document_id,
        "index": index,
        "chunks": chunks,
        "bm25": bm25,
    }

def answer_question(
        query: str,
        model: SentenceTransformer,
        resources: dict,
        conversation_history: list=None,
):
    """Retrieve, rerank and generate an evidence-grounded answer."""

    candidates = search_all_documents(
        query = query,
        model = model,
        resources = resources,
        per_document_k = RERANK_CANDIDATES,
        final_top_k = RERANK_CANDIDATES,
    )

    reranked = rerank_chunks(
        query = query,
        chunks = candidates,
        top_k = FINAL_TOP_K,
    )

    selected_chunks = select_diverse_chunks(
        chunks = reranked,
        resources = resources,
        top_k = FINAL_TOP_K
    )

    result = build_context(
        selected_chunks = selected_chunks,
        resources = resources,
    )

    if not results:
        raise ValueError("No evidence found.")

    answer = generate_answer(
        query,
        results,
        conversation_history or [],
        )

    return answer, results

    
if __name__ == "__main__":
    pdf_paths = []

    while True:
        pdf_path = input("Enter pdf path (or type 'done'): ").strip()

        if pdf_path.lower() == "done":
            break

        if not pdf_path:
            continue
        pdf_paths.append(pdf_path)

    if not pdf_paths:
        print("No PDFs selected. Exiting.")
        exit()     

    try:
        print("\nLoading embedding model...")
        model = SentenceTransformer(MODEL_NAME)

        selected_document_ids = []

        for pdf_path in pdf_paths:
            document_id = get_document_id(pdf_path)

            try:
                index, chunks = load_vector_store(document_id)
                print(f"Loading existing index: {pdf_path}")

            except FileNotFoundError:
                print(f"\nProcessing new PDF: {pdf_path}")
                pages = extract_text_from_pdf(pdf_path)
                chunks = chunk_pages(pages)

                print(f"Pages extracted: {len(pages)}")
                print(f"Chunks created: {len(chunks)}")

                index = build_vector_index(chunks, model)
                save_vector_store(index, chunks, document_id)

                print(f"Index saved : {pdf_path}")

            selected_document_ids.append(document_id)

        print(f"\n {len(selected_document_ids)} PDFs ready for research!")

        print("\nSemantic search is ready!")
        print("Type 'exit' to stop.")

        conversation_history = []

        resources = load_search_resources(selected_document_ids)

        while True:
            query = input("\nAsk a question: ").strip()

            if query.lower() == "exit":
                break

            try:
                search_query = query

                results = search_all_documents(
                    query = search_query,
                    model=model,
                    resources = resources,
                    per_document_k = 4,
                    final_top_k=8,
                )

                print("\nGenerating research answer...")
                answer = generate_answer(query, results, conversation_history)

                conversation_history.append({
                    "role": "user",
                    "content": query
                })

                conversation_history.append({
                    "role": "assistant",
                    "content": answer
                })

                print("\n=== ResearchPilot Answer ===\n")
                print(answer)

                print("\n=== Retrieved Evidence ===")
                for rank, result in enumerate(results, start=1):
                    print(
                        f"\n-- Result {rank} | "
                        f"Page: {result['page']} | "
                    )
                    print(f"RRF Score: {result['score']:.4f}")
                    print(f"Semantic Score: {result['semantic_score']}")
                    print(f"BM25 Score: {result['bm25_score']}")
                    print(f"Source: {result['source']}")
                    print(f"Document ID: {result['document_id']}")
                    print(f"Text: {result['text']}")

            except ValueError as error:
                print(f"Error generating answer: {error}")

    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
