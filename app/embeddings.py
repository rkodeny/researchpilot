import faiss 
import numpy as np
from sentence_transformers import SentenceTransformer
from app.chunking import chunk_pages
from app.ingestion import extract_text_from_pdf 
from app.generator import generate_answer
from app.vector_store import get_document_id, save_vector_store, load_vector_store


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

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

def search_chunks(
        query : str,
        chunks : list[dict],
        index,
        model :SentenceTransformer,
        top_k : int = 5,
) -> list[dict]:
    """Retrieve the most semantically similar text chunks."""

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if not chunks:
        return []

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    query_embedding = model.encode(
        [query],
        convert_to_numpy = True,
        normalize_embeddings = True,
    )

    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    k = min(top_k, len(chunks))
    scores, indices = index.search(query_embedding, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        result = chunks[int(idx)].copy()
        result["score"] = float(score)
        results.append(result)

    return results

def search_all_documents(
        query : str,
        model : SentenceTransformer,
        document_ids : list[str],
        per_document_k : int = 4,
        final_top_k : int = 8,
)-> list[dict]:
    """Search across selected PDF documents."""

    if not document_ids:
        raise FileNotFoundError("No documents selected.")

    if per_document_k <=0 or final_top_k <=0:
        raise ValueError("Retrieval limits must be positive.")

    all_results=[]

    for document_id in document_ids:
        index, chunks = load_vector_store(document_id)
        
        results = search_chunks(
            query=query,
            chunks=chunks,
            index=index,
            model=model,
            top_k=per_document_k,
        )

        for result in results:
            result["document_id"] = document_id
            all_results.append(result)


    all_results.sort(key = lambda result: result["score"], reverse=True)

    return all_results[:final_top_k]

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

        while True:
            query = input("\nAsk a question: ").strip()

            if query.lower() == "exit":
                break

            try:
                results = search_all_documents(
                    query=query,
                    model=model,
                    document_ids = selected_document_ids,
                    per_document_k = 4,
                    final_top_k=8,
                )

                print("\nGenerating research answer...")
                answer = generate_answer(query, results)

                print("\n=== ResearchPilot Answer ===\n")
                print(answer)

                print("\n=== Retrieved Evidence ===")
                for rank, result in enumerate(results, start=1):
                    print(
                        f"\n-- Result {rank} | "
                        f"Page: {result['page']} | "
                        f"Score: {result['score']:.3f} --"
                    )
                    print(f"Source: {result['source']}")
                    print(f"Document ID: {result['document_id']}")
                    print(result["text"])

            except ValueError as error:
                print(f"Error generating answer: {error}")

    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
