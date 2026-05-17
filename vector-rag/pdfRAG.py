"""
Vector-based RAG over a PDF.

talkToPDF.py stuffs the whole PDF into the prompt (breaks on big PDFs).
This file splits the PDF -> embeds chunks -> stores them in FAISS, then at
query time retrieves only the top-k most relevant chunks and sends those to
the LLM.

    PDF -> Load -> Chunk -> Embed -> FAISS
                                       |
                       Question -> Embed -> top-k -> Prompt -> LLM -> Answer
"""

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

# Step 1: load PDF -> one Document per page (with .page_content + .metadata["page"]).
pages = PyPDFLoader(str(PDF_PATH)).load()

# Step 2: chunk. ~1000 chars per chunk, 150-char overlap so answers that straddle
# a chunk boundary still appear intact in at least one chunk. Default separators
# split on paragraphs -> newlines -> sentences -> words, which keeps related text together.
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)
print(f"[load] {len(pages)} pages -> {len(chunks)} chunks")

# Step 3: embed every chunk and build an in-memory FAISS index. The SAME
# embedding model is used here and for the query below; mixing models breaks
# similarity search because the vectors live in different spaces.
retriever = FAISS.from_documents(
    chunks,
    GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"),
).as_retriever(search_kwargs={"k": 4})  # k too low -> miss answer; too high -> noise

# Step 4: prompt. "Use ONLY the context, else say I don't know" is the simplest
# hallucination guardrail in a RAG system.
prompt = ChatPromptTemplate.from_template(
    """You are a helpful AI support assistant. Answer the user's question
using ONLY the context below. If the answer is not contained in the context,
say "I don't know based on the provided document." Do not invent facts.

Context:
{context}

User question: {question}
"""
)


def format_docs(docs):
    """List[Document] -> one string for {context}, with [page N] markers so the LLM can cite."""
    return "\n\n---\n\n".join(
        f"[page {d.metadata.get('page')}]\n{d.page_content}" for d in docs
    )


# Step 5: retrieve once, then run prompt -> LLM -> string. Doing retrieval
# outside the chain (instead of via RunnablePassthrough + dict-piping) means
# we call the embedding API exactly once per question, and we still have the
# docs around to print as sources at the end.
docs = retriever.invoke(QUESTION)
chain = prompt | ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0) | StrOutputParser()
answer = chain.invoke({"context": format_docs(docs), "question": QUESTION})

print(f"\nQ: {QUESTION}\nA: {answer}")
