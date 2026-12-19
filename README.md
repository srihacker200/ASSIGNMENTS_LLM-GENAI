# Week 3: Embeddings, Semantic Search and RAG

This project implements document retrieval and question answering for a
text-based PDF. It uses:

- `pypdf` for PDF text and page extraction
- TF-IDF word embeddings and cosine similarity for semantic retrieval
- Page-aware overlapping chunks
- A strict evidence check that returns the required not-found response
- Streamlit for the interactive chat interface

## Features

- Load the included `sample_study_notes.pdf` or upload another text PDF
- Ask questions in plain language
- Retrieve relevant passages with similarity scores
- Display answer sources with PDF page numbers
- Test 500-character and 1000-character chunk sizes
- Return `I could not find this in the document` when evidence is insufficient

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL shown by Streamlit.

## Run in Google Colab

Upload `rag_core.py`, `app.py`, `sample_study_notes.pdf`, and
`requirements.txt` to Colab, install requirements, then use:

```python
!pip install -r requirements.txt
!streamlit run app.py &>/content/streamlit.log &
```

## Files

- `app.py`: Streamlit question-answer interface
- `rag_core.py`: PDF extraction, chunking, embeddings, and retrieval
- `week3_evaluation.py`: ten-question retrieval comparison
- `week3_sample_answers.py`: sample answers and page references
- `sample_study_notes.pdf`: included test study document
- `requirements.txt`: project dependencies

## Assignment 3 evaluation

Run:

```bash
python week3_evaluation.py
```

This creates `retrieval_evaluation.csv` and compares both chunk sizes for
ten questions. The table records the highest page, similarity, and whether
the retrieved passages contain the answer.
