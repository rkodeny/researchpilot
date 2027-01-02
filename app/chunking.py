from app.config import MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from app.ingestion import extract_text_from_pdf
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer
from functools import lru_cache

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@lru_cache(maxsize=1) # prevents repeatedly loading the tokeznizer
def get_tokenizer():
    """Load and cache the embedding model tokenizer."""

    return AutoTokenizer.from_pretrained(MODEL_NAME)

def count_tokens(text:str) -> int:
    """Counts token without adding special model tokens."""

    tokenizer = get_tokenizer()

    return len(
        tokenizer.encode(
            text,
            add_special_tokens = False,
            truncation = False,
            verbose = False
        )
    )

# split long text to fit in desired chunk size 
def split_long_sentence(sentence: str, max_size: int) -> list[str]:
    """split oversized sentences without losing words."""

    if max_size <= 0:
        raise ValueError("max_size must be positive")

    words = sentence.split()
    parts = []
    current = ""

    for word in words:

        # handling individual words exceeding max_size
        if len(word) > max_size:
            if current:
                parts.append(current)
                current = ""

            # string slicing
            for i in range(0, len(word), max_size):
                piece = word[i:i + max_size]

                if len(piece) == max_size:
                    parts.append(piece)
                else:
                    current = piece

            continue
        
        candidate = f"{current} {word}".strip()

        if len(candidate) > max_size and current:
            parts.append(current)
            current = word
        else:
            current = candidate

    if current:
        parts.append(current)

    return parts

def split_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Split oversized text while preserving the original character."""

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    tokenizer = get_tokenizer()
    parts = []

    while count_tokens(text) > max_tokens:

        encoding = tokenizer(
            text,
            add_special_tokens = False,
            truncation = False,
            return_offsets_mapping = True
        )

        offsets = encoding["offset_mapping"]
        end = offsets[max_tokens- 1][1]

        # Recheck because tokenization can change at boundaries
        while end > 0  and count_tokens(text[:end]) > max_tokens:
            end -= 1

        if end == 0:
            raise ValueError("Unable to split text safely")

        parts.append(text[:end])
        text = text[end:]

    if text.strip:
        parts.append(text)

    return parts

# verify valid chunk size and preserve context in next chunk using overlap text size
# find out heading and mention them when chunk body when content is related to it
def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,    
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split Markdown text into sentence-aware chunks, keeping headings attached."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()

    if not text:
        return []

    sections = []
    current_heading = ""
    current_body = []

    for line in text.splitlines():
        stripped = line.strip()

        if stripped.startswith("#"):
            if current_heading or current_body:
                sections.append((current_heading, current_body)) 

            current_heading = stripped
            current_body = []
        else:
            current_body.append(line)

    if current_heading or current_body:
        sections.append((current_heading, current_body))

    chunks = []

    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()

        if not body:
            continue

        # reserve token budget for the heading
        if count_tokens(heading) >= chunk_size:
            chunks.extend(split_by_tokens(heading, chunk_size))
            heading = ""

        prefix = f"{heading}\n" if heading else ""
        available_size = chunk_size - count_tokens(prefix) 

        sentences = sent_tokenize(body.replace("\n", " "))

        expanded_sentences = []

        for sentence in sentences:
            expanded_sentences.extend(
                split_by_tokens(sentence, available_size))

        current = []

        def build_chunk(items):
            return prefix + " ".join(items).strip()

        for sentence in expanded_sentences:
            candidate = build_chunk(current + [sentence])

            if current and count_tokens(candidate) > chunk_size:
                chunks.append(build_chunk(current))

                # preserve recent complete sentences
                overlap_sentences = []

                for previous in reversed(current):
                    proposed = [previous] + overlap_sentences

                    if count_tokens(" ".join(proposed)) > overlap:
                        break

                    overlap_sentences = proposed 

                current = overlap_sentences

                # prevent overlap from causing overflow
                while current and count_tokens(
                    build_chunk(current + [sentence])
                ) > chunk_size:
                    current.pop(0)

            current.append(sentence)

        if current:
            chunks.append(build_chunk(current))

        # final safety validation
        for chunk in chunks:
            if count_tokens(chunk) > chunk_size:
                raise ValueError("Chunks exceed token limit")

        return chunks
    
        # save chunks when retrieved and matches specification
        def save_chunk(sentence_list):
            content = " ".join(sentence_list).strip()

            if heading:
                content = f"{heading}\n{content}" 

            if content:
                chunks.append(content)

        for sentence in expanded_sentences:
            candidate = " ".join(current + [sentence])

            if current and len(candidate) > available_size:
                save_chunk(current)

                # Retain recent complete sentences as overlap
                overlap_sentences = []
                overlap_length = 0

                for previous in reversed(current):
                    added_length = len(previous) + 1

                    if overlap_length + added_length > overlap:
                        break

                    overlap_sentences.insert(0, previous)
                    overlap_length += added_length 

                current = overlap_sentences

            current.append(sentence)

        if current:
            save_chunk(current)

    return chunks

def chunk_pages(
        pages : list[dict],
        chunk_size : int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """create page-level parent and child relationships."""

    all_chunks = []

    for page in pages:

        page_chunks = chunk_text(
            page["text"],
            chunk_size = chunk_size,
            overlap = overlap 
        )

        parent_id = f"page_{page['page']}"

        for chunk_number, text in enumerate(page_chunks, start=1):
            all_chunks.append({
                "chunk_id": len(all_chunks),
                "parent_id": parent_id,
                "source": page["source"],
                "page": page["page"],   
                "chunk_number": chunk_number,
                "total_chunks": len(page_chunks),
                "token_count": count_tokens(text),
                "text": text
            })

    return all_chunks

def expand_context(
        chunk: dict,
        all_chunks: list[dict],
        window: int = 1,        
) -> str:
    """Retrieve neighbouring chunks from the same parent."""

    if window < 0:
        raise ValueError("window cannot be negative")

    parent_id = chunk["parent_id"]
    position = chunk["chunk_number"]

    neighbours = [
        item for item in all_chunks
        if item["parent_id"] == parent_id 
        and item["source"] == chunk["source"]
        and abs(item["chunk_number"] - position) <= window 
    ]

    neighbours.sort(
        key = lambda item: item["chunk_number"]
    )
    
    return "\n\n".join(
        item["text"] for item in neighbours    
    )


if __name__ == "__main__":
    pdf_path = input("Enter the path to PDF file: ").strip()

    try:
        pages = extract_text_from_pdf(pdf_path)
        chunks = chunk_pages(pages)

        print(f"\nPages extracted: {len(pages)}")
        print(f"Chunks created: {len(chunks)}")

        for chunk in chunks:
            print(f"\nPage: {chunk['page']}")
            print(chunk["text"][:500])

    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")