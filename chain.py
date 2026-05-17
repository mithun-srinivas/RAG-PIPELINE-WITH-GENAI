import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

os.environ["GOOGLE_API_KEY"] = "YOUR-API_KEY"

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

prompt = ChatPromptTemplate.from_template(
    """You are a helpful AI support assistant answer as a support executive.

User question: {question}
"""
)

chain = prompt | model

response = chain.invoke({"question": "Who is the president of OSCode BMSIT ?"})
print(response.content)
