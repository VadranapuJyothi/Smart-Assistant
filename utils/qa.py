from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document

def document_qa(path: str, question: str) -> str:
    # 1️⃣ Load document (PDF / TXT)
    if path.lower().endswith(".pdf"):
        loader = PyPDFLoader(path)
        documents = loader.load()
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        documents = [Document(page_content=text)]

    # 2️⃣ Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)

    # 3️⃣ Local embeddings (no API quota)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = FAISS.from_documents(chunks, embeddings)

    # 4️⃣ Retrieve top-k chunks
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    retrieved_docs = retriever.invoke(question)
    context = "\n".join(doc.page_content for doc in retrieved_docs)

    # 5️⃣ Gemini LLM to answer
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0.2)

    prompt = f"""
    Answer ONLY using the context below.
    If the answer is not found, say "Not found in document".

    Context:
    {context}

    Question:
    {question}
    """

    return llm.invoke(prompt).content
