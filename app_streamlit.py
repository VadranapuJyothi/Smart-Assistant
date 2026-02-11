import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY missing in .env")
    st.stop()

from utils.qa import document_qa
from utils.summarizer import summarize_file

st.set_page_config(page_title="GenAI Assistant", layout="wide")

st.title("🤖 Smart GenAI Assistant")

option = st.selectbox(
    "Choose:",
    (
        "Select",
        "Ask Questions",
        "Summarize (5 points)"
    )
)

uploaded = st.file_uploader(
    "Upload file",
    type=["pdf","txt","xls","xlsx"]
)

if uploaded:

    temp = f"temp_{uploaded.name}"

    with open(temp,"wb") as f:
        f.write(uploaded.read())

    # ---------- QA ----------
    if option == "Ask Questions":

        q = st.text_input("Ask anything from the file")

        if st.button("Get Answer") and q:
            with st.spinner("Thinking..."):
                ans = document_qa(temp, q)
                st.success(ans)

    # ---------- SUMMARY ----------
    elif option == "Summarize (5 points)":

        if st.button("Summarize"):
            with st.spinner("Summarizing..."):
                s = summarize_file(temp)
                st.success(s)

    os.remove(temp)
