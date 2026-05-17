import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader

os.environ["GOOGLE_API_KEY"] = "YOUR-API_KEY"

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

prompt = ChatPromptTemplate.from_template(
    """You are a helpful AI support assistant answer as a support executive.
    context: {context}

User question: {question}
"""
)

# Load PDF
file_path = "./docs/test.pdf"
loader = PyPDFLoader(file_path)
docs = loader.load()

# Combine all pages text
pdf_text = "\n\n".join([doc.page_content for doc in docs])

chain = prompt | model

response = chain.invoke({"context" : pdf_text, "question": "Who is the President of OSCode BMSIT Chapter"})
print(response.content)
