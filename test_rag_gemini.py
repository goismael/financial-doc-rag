from dotenv import load_dotenv
import os
from pathlib import Path
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
current_dir = Path(__file__).parent
load_dotenv(dotenv_path=current_dir / '.env')

print("🚀 Starting RAG system...")

# 1. Create a sample document
sample_text = """
Financial Services Compliance Guide

Lending Standards:
All loan applications must be reviewed within 48 hours. Credit scores above 700 qualify for premium rates.
Documentation requirements include proof of income, employment verification, and credit history.

Risk Management:
Monthly audits are required for all high-value transactions. Anti-money laundering checks must be performed
on all new accounts. Suspicious activity must be reported within 24 hours.

Customer Service:
Response time for customer inquiries should not exceed 2 business days. All complaints must be logged
and resolved within 10 business days.
"""

# Save sample document
with open("sample_financial_doc.txt", "w") as f:
    f.write(sample_text)

# 2. Load document
print("📄 Loading document...")
loader = TextLoader("sample_financial_doc.txt")
documents = loader.load()

# 3. Split into chunks
print("✂️  Splitting document...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# 4. Create embeddings
print("🧮 Creating embeddings...")
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001"
)

# 5. Create vector store
print("💾 Building vector database...")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# 6. Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 7. Create LLM
print("🤖 Initializing Gemini...")
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-exp",  # Updated model name
    temperature=0,
    convert_system_message_to_human=True
)

# 8. Create RAG prompt
template = """Answer the question based only on the following context:

Context: {context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)

# 9. Create RAG chain using LCEL (LangChain Expression Language)
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 10. Test with questions
print("\n" + "="*60)
print("RAG SYSTEM READY - Testing with sample questions")
print("="*60 + "\n")

questions = [
    "What are the lending standards?",
    "How quickly must loan applications be reviewed?",
    "What is required for risk management?"
]

for i, question in enumerate(questions, 1):
    print(f"\n🔍 Question {i}: {question}")
    answer = rag_chain.invoke(question)
    print(f"💡 Answer: {answer}")
    print("-" * 60)

print("\n✅ RAG system test complete!")