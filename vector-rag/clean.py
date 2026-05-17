import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

os.environ["GOOGLE_API_KEY"] = "YOUR-API_KEY"

PDF_PATH = Path(__file__).parent / "test2.pdf"
QUESTION = "Who is the President of OSCode BMSIT Chapter"

pages = PyPDFLoader(str(PDF_PATH)).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)
print(f"[load] {len(pages)} pages -> {len(chunks)} chunks")

retriever = FAISS.from_documents(
    chunks,
    GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"),
).as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context. If it's not in the context,
say "I don't know based on the provided document."

Context:
{context}

Question: {question}
"""
)

format_docs = lambda docs: "\n\n---\n\n".join(
    f"[page {d.metadata.get('page')}]\n{d.page_content}" for d in docs
)

docs = retriever.invoke(QUESTION)
chain = prompt | ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0) | StrOutputParser()
answer = chain.invoke({"context": format_docs(docs), "question": QUESTION})

print(f"\nQ: {QUESTION}\nA: {answer}\n\n--- sources ---")
for i, d in enumerate(docs, 1):
    print(f"{i}. [page {d.metadata.get('page')}] {d.page_content[:200].replace(chr(10), ' ')}...")
