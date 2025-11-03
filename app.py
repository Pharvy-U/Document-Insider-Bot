import streamlit as st
# from langchain_ollama import Ollama
from langchain_community.llms import Ollama
from langchain_community.document_loaders import PyPDFLoader, TextLoader
# from langchain.embeddings import OllamaEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
import os
import tempfile

# ---------- Streamlit UI Setup ----------
st.set_page_config(page_title="LLaMA RAG Chat", page_icon="🦙", layout="wide")
st.title("🦙 LLaMA-Powered RAG Chatbot")
st.markdown("Upload your document and chat with an AI about its content!")

# ---------- Sidebar for Document Upload ----------
uploaded_file = st.sidebar.file_uploader("Upload a PDF or text file", type=["pdf", "txt"])

# Initialize session state for QA chain
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if uploaded_file:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    # Load document
    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(temp_path)
    else:
        loader = TextLoader(temp_path)

    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    docs = splitter.split_documents(documents)

    # Create embeddings and vector store
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Create retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Initialize LLaMA model
    llm = Ollama(model="llama3", temperature=0)

    # Build RAG chain
    st.session_state.qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
    )

    st.success("✅ Document processed! You can now chat below.")

# ---------- Chat Interface ----------
if st.session_state.qa_chain:
    user_query = st.chat_input("Ask something about the document...")
    if user_query:
        with st.spinner("Thinking..."):
            response = st.session_state.qa_chain.invoke({"query": user_query})
        st.chat_message("user").markdown(user_query)
        st.chat_message("assistant").markdown(response["result"])
else:
    st.info("Please upload a document from the sidebar to begin chatting.")
