# Financial Document Q&A System

A RAG (Retrieval-Augmented Generation) system for intelligent querying of financial documents using LangChain and Google Gemini.

![Demo Screenshot](screenshot.png)

## 🎯 Problem Statement

Financial professionals spend hours searching through documents for specific information. This system provides instant, accurate answers with source citations.

## ✨ Features

- 📄 Multi-format document support (PDF, TXT)
- 🔍 Semantic search using vector embeddings
- 💬 Natural language Q&A interface
- 📚 Source citation for compliance
- ⚡ Fast response times with Gemini 2.0
- 💰 Cost-optimized (95% cheaper than GPT-4)

## 🏗️ Architecture
```
Documents → PDF Loader → Text Splitter → Embeddings → ChromaDB
                                                          ↓
User Question → Retrieval → Context + Question → Gemini → Answer
```

## 🛠️ Tech Stack

- **LLM**: Google Gemini 2.0 Flash
- **Framework**: LangChain
- **Vector DB**: ChromaDB
- **Embeddings**: Google text-embedding-001
- **UI**: Streamlit
- **Language**: Python 3.13

## 📦 Installation

\`\`\`bash
# Clone repository
git clone https://github.com/goismael/financial-doc-rag
cd financial-doc-rag

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Create .env file
echo GOOGLE_API_KEY=your_key_here > .env
\`\`\`

## 🚀 Usage

\`\`\`bash
# 1. Add documents to /documents folder

# 2. Index documents
python ingest_pdfs.py

# 3. Run the app
streamlit run app.py
\`\`\`

## 💡 Example Queries

- "What are the lending standards?"
- "How quickly must loan applications be reviewed?"
- "What documentation is required for loans?"

## 🎓 Key Learnings

- Implemented production-ready RAG architecture
- Optimized chunk size and overlap for financial documents
- Cost-conscious LLM selection (Gemini vs GPT-4)
- Source citation for compliance requirements

## 🔮 Future Enhancements

- [ ] Add document upload via UI
- [ ] Implement conversation memory
- [ ] Add authentication/user management
- [ ] Deploy to cloud (Streamlit Cloud/AWS)
- [ ] Add evaluation metrics dashboard

## 📈 Performance

- Average query time: <2 seconds
- Retrieval accuracy: [Add metrics after testing]
- Cost per 1000 queries: ~$0.10

## 📝 License

MIT

## 👤 Author

**Ismael Wedrago**
- LinkedIn: [ismael-o-994311112](https://www.linkedin.com/in/ismael-o-994311112/)
- GitHub: [@goismael](https://github.com/goismael)
- Website: [ismaelo.com](https://www.ismaelo.com)