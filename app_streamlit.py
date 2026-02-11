import os
import streamlit as st
from dotenv import load_dotenv

# ---------- LOAD ENV (MUST BE AT TOP) ----------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("❌ GOOGLE_API_KEY not found. Please check your .env file.")
    st.stop()

# ---------- IMPORT PROJECT MODULES ----------
from utils.qa import document_qa
from utils.summarizer import summarize_file

# ---------- STREAMLIT CONFIG ----------
st.set_page_config(
    page_title="Smart Multi-Input GenAI Assistant",
    layout="wide"
)

st.title("🤖 Smart Multi-Input GenAI Assistant")
st.markdown("Ask questions from **PDF/TXT files** or get a **5-point summary** using Gemini + RAG.")

# ---------- OPTION SELECTION ----------
option = st.selectbox(
    "Select an option:",
    (
        "Select...",
        "1. PDF Question Answering",
        "2. TXT Question Answering",
        "3. Summarize PDF/TXT (5 points)"
    )
)

# ---------- FILE UPLOAD ----------
if option != "Select...":

    if "PDF Question" in option:
        uploaded_file = st.file_uploader("📄 Upload PDF file", type=["pdf"])
    else:
        uploaded_file = st.file_uploader("📄 Upload PDF or TXT file", type=["pdf", "txt"])

    if uploaded_file:
        # Save uploaded file
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

        # ---------- QUESTION ANSWERING ----------
        if "Question Answering" in option:
            question = st.text_input("❓ Enter your question")

            if st.button("Get Answer"):
                if not question.strip():
                    st.warning("Please enter a question.")
                else:
                    with st.spinner("🔍 Analyzing document and generating answer..."):
                        try:
                            answer = document_qa(temp_path, question)
                            st.success("✅ Answer")
                            st.write(answer)
                        except Exception as e:
                            st.error(f"❌ Error: {e}")

        # ---------- SUMMARIZATION ----------
        elif "Summarize" in option:
            if st.button("Summarize"):
                with st.spinner("📝 Generating 5-point summary..."):
                    try:
                        summary = summarize_file(temp_path)
                        st.success("📌 Summary")
                        st.write(summary)
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

        # ---------- CLEANUP ----------
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ---------- FOOTER ----------
st.markdown("---")
st.caption("🚀 Built with Streamlit, LangChain, Gemini & RAG")
