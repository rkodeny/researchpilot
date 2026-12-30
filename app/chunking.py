from app.ingestion import extract_text_from_pdf
from nltk.tokenize import sent_tokenize

# split long text to fit in desired chunk size 
def split_long_sentence(sentence: str, max_size: int) -> list[str]:
    """split oversized sentences without losing words."""
    words = sentence.split()
    parts = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()

        if len(candidate) > max_size and current:
            parts.append(current)
            current = word
        else:
            current = candidate

    if current:
        parts.append(current)

    return parts

# verify valid chunk size and preserve context in next chunk using overlap text size
# find out heading and mention them when chunk body when content is related to it
def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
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

        #split sentences that exceed available chunk size.
        available_size = chunk_size - len(heading) - 1 

        if available_size <= 0:
            available_size = chunk_size

        sentences = sent_tokenize(body.replace("\n", " "))
        
        expanded_sentences = []

        for sentence in sentences:
            expanded_sentences.extend(
                split_long_sentence(sentence, available_size)
            )

        current = []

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
        chunk_size : int = 1000,
        overlap: int = 150,
) -> list[dict]:
    """chunk extracted PDF pages while preserving source metadata."""

    all_chunks = []

    for page in pages:
        page_chunks = chunk_text(
            page["text"],
            chunk_size = chunk_size,
            overlap = overlap 
        )
# enumerate : keeps both chunk_number and text assigned together as metadata using dictionary
        for chunk_number, text in  enumerate(page_chunks, start = 1):
            all_chunks.append({
                "chunk_id" : len(all_chunks),
                "source" : page["source"],
                "page" : page["page"],
                "chunk_number" : chunk_number,
                "text" : text,
            })    

    return all_chunks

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