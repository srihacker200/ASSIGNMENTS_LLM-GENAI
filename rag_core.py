import re
from io import BytesIO
from typing import Iterable

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ANSWER_NOT_FOUND = "I could not find this in the document"


def extract_pdf_pages(pdf_source) -> list[dict]:
    """Extract selectable text from a PDF while preserving page numbers."""
    if hasattr(pdf_source, "read"):
        pdf_source = pdf_source.read()
    if isinstance(pdf_source, str):
        with open(pdf_source, "rb") as pdf_file:
            pdf_source = pdf_file.read()
    if isinstance(pdf_source, bytes):
        pdf_source = BytesIO(pdf_source)

    reader = PdfReader(pdf_source)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append({"page": page_number, "text": text})
    return pages


def build_chunks(
    pages: Iterable[dict],
    target_chars: int = 500,
    overlap_chars: int = 100,
) -> list[dict]:
    """Split page text into overlapping chunks and retain its source page."""
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    if overlap_chars >= target_chars:
        raise ValueError("overlap_chars must be smaller than target_chars")

    chunks = []
    overlap_chars = min(overlap_chars, target_chars // 2)

    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + target_chars, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "page": page["page"],
                    }
                )
            if end == len(text):
                break
            start = end - overlap_chars

    return chunks


def retrieve_chunks(
    question: str,
    chunks: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """Embed chunks and the question with TF-IDF and rank cosine similarity."""
    if not question.strip():
        raise ValueError("Question cannot be empty")
    if not chunks:
        return []

    documents = [chunk["text"] for chunk in chunks]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(documents + [question])
    document_vectors = matrix[:-1]
    question_vector = matrix[-1]

    similarities = cosine_similarity(question_vector, document_vectors).flatten()
    ranked_positions = similarities.argsort()[::-1]

    results = []
    for position in ranked_positions[: min(top_k, len(chunks))]:
        score = float(similarities[position])
        if score <= 0:
            continue
        results.append(
            {
                "text": chunks[position]["text"],
                "page": chunks[position]["page"],
                "score": score,
            }
        )
    return results
