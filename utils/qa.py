import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document


def document_qa(path, question):

    q = question.lower()

    # ---------- EXCEL ----------
    if path.endswith((".xls", ".xlsx")):

        df = pd.read_excel(path).fillna("")

        # ✅ DIRECT NUMERIC ANSWERS
        if "how many rows" in q:
            return f"This file contains {len(df)} rows."

        if "how many columns" in q:
            return f"This file contains {len(df.columns)} columns."

        if "column names" in q:
            return f"Columns are: {', '.join(df.columns)}"

        # Convert EVERY ROW to text
        documents = []
        for i, row in df.iterrows():
            row_text = ", ".join(
                f"{col}: {row[col]}" 
                for col in df.columns 
                if str(row[col]).strip()
            )
            documents.append(Document(page_content=row_text))

    # ---------- PDF ----------
    elif path.endswith(".pdf"):
        documents = PyPDFLoader(path).load()

    # ---------- TXT ----------
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        documents = [Document(page_content=text)]

    # ---------- RAG ----------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(chunks, embeddings)

    retriever = db.as_retriever(search_kwargs={"k":20})

    docs = retriever.invoke(question)

    context = "\n".join(d.page_content for d in docs)

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0.2
    )

    prompt = f"""
Answer ONLY from the provided context.
If listing items, include ALL items found.
Do not guess.

Context:
{context}

Question:
{question}
"""

    return llm.invoke(prompt).content
