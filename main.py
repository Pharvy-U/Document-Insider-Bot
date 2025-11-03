from langchain_ollama import Ollama
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OllamaEmbeddings
from langchain.chains import RetrievalQA


# Example: single PDF
loader = PyPDFLoader("docs/research_paper.pdf")
documents = loader.load()

# Or for plain text
# loader = TextLoader("docs/article.txt")
# documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
docs = splitter.split_documents(documents)

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = Ollama(model="llama3")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",  # simplest RAG method
)

# query = "Summarize the main idea of this research paper."
# response = qa_chain.invoke({"query": query})
# print(response["result"])

while True:
    user_input = input("You: ")
    if user_input.lower() in ["quit", "exit"]:
        break
    answer = qa_chain.invoke({"query": user_input})
    print("LLaMA:", answer["result"])
