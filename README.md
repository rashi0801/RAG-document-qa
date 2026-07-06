# RAG Document QA System

A Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content using Google's Gemini model, LangChain, Hugging Face embeddings, and FAISS.

## Features

- Upload one or more PDF documents
- Extract and process text from PDFs
- Generate embeddings using Hugging Face
- Store embeddings in a FAISS vector database
- Ask questions in natural language
- Get context-aware answers using Gemini

## Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini API
- Hugging Face Embeddings
- FAISS

## Project Structure

```
RAG_project/
│── app.py
│── rag.py
│── requirements.txt
│── README.md
│── data/
│── .gitignore
```

## Installation

1. Clone the repository

```bash
git clone https://github.com/rashi0801/RAG-document-qa.git
```

2. Create a virtual environment

```bash
python -m venv .venv
```

3. Activate it

Windows:

```bash
.venv\Scripts\activate
```

4. Install dependencies

```bash
pip install -r requirements.txt
```

5. Create a `.env` file

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

6. Run the application

```bash
streamlit run app.py
```

## Future Improvements

- Chat history
- Support for DOCX files
- Better retrieval strategies
- Deployment on Streamlit Community Cloud

## Author

Rashi Jain