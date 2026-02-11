from dotenv import load_dotenv
load_dotenv()

from utils.qa import document_qa
from utils.summarizer import summarize_file
from langchain_google_genai import ChatGoogleGenerativeAI

# Gemini LLM (optional general use)
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0.3)

def menu():
    print("\nSmart Multi-Input GenAI Assistant")
    print("1. Document Question Answering (PDF/TXT/EXCEL)")
    print("2. Summarize Document (PDF/TXT/EXCEL - 5 points)")
    print("3. Exit\n")

def router(choice):
    if choice == "1":
        path = input("Enter file path (pdf/txt/xls/xlsx): ").strip()
        question = input("Enter your question: ").strip()
        return document_qa(path, question)

    elif choice == "2":
        path = input("Enter file path (pdf/txt/xls/xlsx): ").strip()
        return summarize_file(path)

    elif choice == "3":
        return None

    else:
        return "Invalid choice. Please select 1, 2, or 3."

if __name__ == "__main__":
    while True:
        menu()
        choice = input("Select option: ").strip()

        if choice == "3":
            print("Exiting...")
            break

        try:
            response = router(choice)
            if response:
                print("\nAnswer:\n", response, "\n")
        except Exception as e:
            print(f"\n⚠️ Error: {e}\n")
