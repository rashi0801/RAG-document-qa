import os
from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Load environment variables
load_dotenv()

# -----------------------------
# Load PDF Documents
# -----------------------------
def load_documents():
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()
    return documents


# -----------------------------
# Split Documents into Chunks
# -----------------------------
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    return chunks


# -----------------------------
# Create Embedding Model
# -----------------------------
def get_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings


# -----------------------------
# Create and Save FAISS Vector Store
# -----------------------------
def create_vector_store(chunks):
    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    vector_store.save_local("faiss_index")

    return vector_store


# -----------------------------
# Load Existing FAISS Vector Store
# -----------------------------
def load_vector_store():
    embeddings = get_embeddings()

    vector_store = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store


# -----------------------------
# Create QA Chain
# -----------------------------
def get_qa_chain():

    vector_store = load_vector_store()

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain


# -----------------------------
# Ask Question
# -----------------------------
def ask_question(question):

    qa_chain = get_qa_chain()

    result = qa_chain.invoke(
        {"query": question}
    )

    return result