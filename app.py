from dotenv import load_dotenv
load_dotenv()

from utils.qa import document_qa
from utils.summarizer import summarize_file
from langchain_google_genai import ChatGoogleGenerativeAI

# Gemini LLM for general answers
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0.3)

def menu():
    print("\nSmart Multi-Input GenAI Assistant")
    print("1. PDF Question Answering")
    print("2. TXT Question Answering")
    print("3. Summarize PDF/TXT (5 points)")
    print("4. Exit\n")

def router(choice):
    if choice == "1":
        path = input("Enter PDF file path: ").strip()
        question = input("Enter your question: ").strip()
        return document_qa(path, question)

    elif choice == "2":
        path = input("Enter TXT file path: ").strip()
        question = input("Enter your question: ").strip()
        return document_qa(path, question)

    elif choice == "3":
        path = input("Enter PDF/TXT file path: ").strip()
        return summarize_file(path)

    elif choice == "4":
        return None

    else:
        return "Invalid choice. Please select 1, 2, 3, or 4."

if __name__ == "__main__":
    while True:
        menu()
        choice = input("Select option: ").strip()

        if choice == "4":
            print("Exiting...")
            break

        try:
            response = router(choice)
            print("\nAnswer:\n", response, "\n")
        except Exception as e:
            print(f"\n⚠️ Error: {e}\n")
