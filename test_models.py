from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI()
print(llm.list_models())
