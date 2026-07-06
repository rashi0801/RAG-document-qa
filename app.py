import streamlit as st
from rag import (
    load_documents,
    split_documents,
    create_vector_store,
    ask_question
)

st.set_page_config(page_title="Document Question Answering")

st.title("📄 Document Question Answering (RAG)")

st.write("Ask questions from your PDF documents.")

# Create Vector Database
if st.button("Create Vector Database"):

    with st.spinner("Processing PDFs..."):

        docs = load_documents()
        chunks = split_documents(docs)
        create_vector_store(chunks)

    st.success("✅ Vector Database Created Successfully!")

# Ask Question
question = st.text_input("Ask a Question")

if question:

    with st.spinner("Searching Documents..."):

        result = ask_question(question)

    st.subheader("Answer")
    st.write(result["result"])

    st.subheader("Source Documents")

    for doc in result["source_documents"]:
        st.write("📄", doc.metadata["source"])