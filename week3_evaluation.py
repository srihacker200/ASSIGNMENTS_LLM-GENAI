import pandas as pd

from rag_core import build_chunks, extract_pdf_pages, retrieve_chunks


QUESTIONS = [
    "What is retrieval-augmented generation?",
    "Why are document chunks used?",
    "What does an embedding represent?",
    "How is cosine similarity used?",
    "Which process extracts text from a PDF?",
    "What should the system do when evidence is insufficient?",
    "Why should source page numbers be returned?",
    "What is the purpose of overlapping chunks?",
    "Which retrieval step is performed before answer generation?",
    "How does the system reduce hallucinations?",
]


def answer_is_contained(question, results):
    keyword_groups = {
        "retrieval-augmented generation": ["retrieval", "generation", "documents"],
        "document chunks": ["chunk", "passage"],
        "embedding represent": ["embedding", "numbers", "meaning"],
        "cosine similarity": ["cosine", "similarity", "vectors"],
        "extracts text": ["pdf", "extract", "page"],
        "evidence is insufficient": ["could not find", "evidence", "insufficient"],
        "source page numbers": ["page", "source", "reference"],
        "overlapping chunks": ["overlap", "boundary", "context"],
        "retrieval step": ["retrieve", "passage", "question"],
        "hallucinations": ["source", "evidence", "passage"],
    }

    keywords = []
    for phrase, terms in keyword_groups.items():
        if phrase in question.lower():
            keywords = terms
            break

    combined = " ".join(result["text"].lower() for result in results)
    return bool(keywords) and all(
        any(term in combined for term in [keyword])
        for keyword in keywords
    )


def main():
    pages = extract_pdf_pages("sample_study_notes.pdf")
    rows = []

    for chunk_size in (500, 1000):
        chunks = build_chunks(pages, target_chars=chunk_size)
        for question in QUESTIONS:
            results = retrieve_chunks(question, chunks, top_k=3)
            contained = answer_is_contained(question, results)
            highest = max(
                (result["score"] for result in results),
                default=0.0,
            )
            rows.append(
                {
                    "chunk_size": chunk_size,
                    "question": question,
                    "top_pages": ", ".join(
                        str(result["page"]) for result in results
                    ),
                    "top_similarity": round(highest, 4),
                    "retrieved_passages_contain_answer": "Yes" if contained else "No",
                    "retrieved_text": " | ".join(
                        result["text"] for result in results
                    ),
                }
            )

    evaluation = pd.DataFrame(rows)
    evaluation.to_csv("retrieval_evaluation.csv", index=False)
    print(evaluation.to_string(index=False))
    print("\nSaved retrieval_evaluation.csv")


if __name__ == "__main__":
    main()
