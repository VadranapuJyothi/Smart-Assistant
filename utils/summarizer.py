import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI


def summarize_file(path):

    # ---------- EXCEL ----------
    if path.endswith((".xls", ".xlsx")):
        df = pd.read_excel(path).fillna("")
        text = df.to_string()

    # ---------- PDF ----------
    elif path.endswith(".pdf"):
        from langchain_community.document_loaders import PyPDFLoader
        pages = PyPDFLoader(path).load()
        text = "\n".join(p.page_content for p in pages)

    # ---------- TXT ----------
    else:
        with open(path,"r",encoding="utf-8",errors="ignore") as f:
            text = f.read()

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0.3
    )

    prompt = f"""
Summarize this into EXACTLY 5 bullet points:

{text[:12000]}
"""

    return llm.invoke(prompt).content
