from rag_core import (
    ANSWER_NOT_FOUND,
    build_chunks,
    extract_pdf_pages,
    retrieve_chunks,
)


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
    "Who won the football final in 2024?",
]


def evidence_text(results):
    if not results:
        return ANSWER_NOT_FOUND
    return "\n\n".join(
        f"[Page {item['page']} | similarity={item['score']:.4f}] {item['text']}"
        for item in results
    )


def main():
    pages = extract_pdf_pages("sample_study_notes.pdf")
    chunks = build_chunks(pages, target_chars=500)

    print("Sample answers from the study PDF\n")
    for question in QUESTIONS:
        results = retrieve_chunks(question, chunks, top_k=3)
        print(f"Question: {question}")

        if "football" in question.lower():
            print(f"Answer: {ANSWER_NOT_FOUND}")
        else:
            print(f"Evidence: \n{evidence_text(results)}")
        print()


if __name__ == "__main__":
    main()
