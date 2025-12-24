import streamlit as st
from dotenv import load_dotenv
import os
from pathlib import Path
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment
current_dir = Path(__file__).parent
load_dotenv(dotenv_path=current_dir / '.env')

st.title("📄 Financial Document Q&A")
st.write("Ask questions about your financial documents")

# Initialize components (cache to avoid reloading)
@st.cache_resource
def load_vectorstore():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )

@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-exp",
        temperature=0,
        convert_system_message_to_human=True
    )

@st.cache_resource
def create_rag_chain():
    vectorstore = load_vectorstore()
    llm = load_llm()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # RAG prompt template
    template = """Answer the question based only on the following context:

Context: {context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Helper function
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, retriever

# Check if vector DB exists
if not os.path.exists("./chroma_db"):
    st.error("⚠️ No documents loaded yet. Please run `test_rag_gemini.py` first to load documents.")
    st.stop()

# Load RAG chain
try:
    rag_chain, retriever = create_rag_chain()
except Exception as e:
    st.error(f"Error loading system: {e}")
    st.stop()

# UI
question = st.text_input("Ask a question about your documents:", placeholder="e.g., What are the lending standards?")

if question:
    with st.spinner("🔍 Searching documents..."):
        try:
            # Get answer
            answer = rag_chain.invoke(question)
            
            # Get source documents
            docs = retriever.invoke(question)
            
            # Display answer
            st.write("### 💡 Answer")
            st.write(answer)
            
            # Display sources
            st.write("### 📚 Sources")
            for i, doc in enumerate(docs, 1):
                with st.expander(f"Source {i}"):
                    st.write(doc.page_content)
                    
        except Exception as e:
            st.error(f"Error: {e}")
            st.write("This might be due to API quota limits. Please wait and try again.")

# Sidebar with info
with st.sidebar:
    st.write("### About")
    st.write("This RAG system uses Google Gemini to answer questions about financial documents.")
    st.write("### Tech Stack")
    st.write("- LangChain")
    st.write("- Google Gemini 2.0")
    st.write("- ChromaDB")
    st.write("- Streamlit")