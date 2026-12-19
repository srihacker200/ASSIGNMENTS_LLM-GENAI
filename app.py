from pathlib import Path

import streamlit as st

from rag_core import (
    ANSWER_NOT_FOUND,
    build_chunks,
    extract_pdf_pages,
    retrieve_chunks,
)


st.set_page_config(
    page_title="Chat with Your Notes",
    page_icon=":books:",
    layout="wide",
)

st.title("Chat with Your Notes")
st.write(
    "Upload a text-based PDF and ask questions. Answers are generated only "
    "from retrieved passages."
)

uploaded_pdf = st.sidebar.file_uploader(
    "Study PDF",
    type=["pdf"],
    help="The PDF must contain selectable text rather than scanned images.",
)

chunk_size = st.sidebar.selectbox(
    "Chunk size",
    options=[500, 1000],
    index=0,
)

top_k = st.sidebar.slider(
    "Retrieved passages",
    min_value=1,
    max_value=5,
    value=3,
)

default_pdf = Path(__file__).with_name("sample_study_notes.pdf")
pdf_bytes = None
pdf_name = "sample_study_notes.pdf"

if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    pdf_name = uploaded_pdf.name
elif default_pdf.exists():
    pdf_bytes = default_pdf.read_bytes()
    st.caption("Using the included sample PDF.")

question = st.text_area(
    "Your question",
    height=100,
    placeholder="Example: What is the main purpose of a neural network?",
)

if st.button("Ask", type="primary"):
    if pdf_bytes is None:
        st.error("Upload a PDF or use the included sample PDF.")
    elif not question.strip():
        st.error("Enter a question.")
    else:
        try:
            pages = extract_pdf_pages(pdf_bytes)
            chunks = build_chunks(pages, target_chars=chunk_size)
            results = retrieve_chunks(
                question=question,
                chunks=chunks,
                top_k=top_k,
            )

            evidence = "\n\n".join(
                f"[Page {item['page']}] {item['text']}"
                for item in results
            )

            total_evidence = " ".join(
                item["text"].lower()
                for item in results
            )
            question_terms = {
                word.lower().strip(".,?!")
                for word in question.split()
                if len(word.strip(".,?!")) >= 4
            }
            evidence_terms = set(total_evidence.replace("-", " ").split())
            overlap = len(question_terms.intersection(evidence_terms))

            if results and overlap > 0:
                answer = evidence
            else:
                answer = ANSWER_NOT_FOUND

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Source passages")
            for index, item in enumerate(results, start=1):
                st.markdown(
                    f"**{index}. Page {item['page']} "
                    f"(similarity: {item['score']:.4f})**"
                )
                st.write(item["text"])

            st.download_button(
                "Download answer",
                data=(
                    f"Question: {question.strip()}\n\n"
                    f"Answer:\n{answer}\n\n"
                    f"Sources:\n{evidence}"
                ),
                file_name="rag_answer.txt",
                mime="text/plain",
            )
        except Exception as error:
            st.error(f"Could not process {pdf_name}: {error}")
