from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI

def summarize_file(path: str) -> str:
    # Load document
    if path.lower().endswith(".pdf"):
        loader = PyPDFLoader(path)
        docs = loader.load()
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        docs = [{"page_content": text}]

    # Merge text
    text = " ".join(d.page_content if hasattr(d, "page_content") else d["page_content"] for d in docs)

    # Gemini LLM
    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")

    prompt = f"""
    Summarize the following document in exactly 5 bullet points:

    {text}
    """

    return llm.invoke(prompt).content
