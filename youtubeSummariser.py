import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import YoutubeLoader

os.environ["GOOGLE_API_KEY"] = "YOUR-API_KEY"

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

prompt = ChatPromptTemplate.from_template(
    """You are a helpful AI support assistant answer as a support executive.
    context: {context}

User question: {question}
"""
)

video_url = "https://youtu.be/cR57es5oxvA?si=RHExJjzUyKH9VwfW"
loader = YoutubeLoader.from_youtube_url(video_url, add_video_info=False)
docs = loader.load()

youtube_text = "\n\n".join([doc.page_content for doc in docs])

chain = prompt | model

response = chain.invoke({"context": youtube_text, "question": "Summarise this YouTube video"})
print(response.content)
