from langchain_community.document_loaders import PyPDFLoader, TextLoader
import pandas as pd
from langchain_core.documents import Document
def load_document(file_path):
    if file_path.endswith(".pdf"):
        return PyPDFLoader(file_path).load()
    elif file_path.endswith(".txt"):
        return TextLoader(file_path).load()
    elif file_path.endswith((".xls", ".xlsx")):
        df = pd.read_excel(file_path)
        text = df.astype(str).to_string(index=False)
        return [Document(page_content=text)]
    else:
        raise ValueError("Unsupported file type")
