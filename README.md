# 💰 Ask Alex Hormozi - RAG System

AI-powered Q&A system trained on Alex Hormozi's "100M Dollar Offers" book using advanced RAG techniques.

## 🚀 Features

- **Smart Retrieval**: Pinecone vector database with Google embeddings
- **Advanced AI**: Groq's Llama3-70B for intelligent responses  
- **MMR Algorithm**: Maximum Marginal Relevance for diverse results
- **Interactive UI**: Clean Streamlit interface
- **Fast API**: RESTful backend with FastAPI

## 🛠️ Tech Stack

- **Vector DB**: Pinecone
- **LLM**: Groq (Llama3-70B)
- **Embeddings**: Google Generative AI
- **Retrieval**: MMR technique
- **Backend**: FastAPI + Python
- **Frontend**: Streamlit
- **Deployment**: Render

## 📁 Project Structure

```
RAG-F/
├── backend/
│   ├── app.py              # FastAPI server
│   ├── chain.py            # RAG chain logic
│   ├── config.py           # Configuration
│   ├── embed_store.py      # Pinecone + embeddings
│   ├── loader.py           # PDF processing
│   ├── main.py             # Setup script
│   ├── requirements.txt    # Dependencies
│   └── PDF/               # Book storage
├── frontend/
│   ├── streamlit.py       # UI interface
│   └── requirements.txt   # Frontend deps
├── render.yaml            # Deployment config
└── README.md
```

## ⚡ Quick Start

### 1. Clone & Install
```bash
git clone <repo-url>
cd RAG-F

# Backend
cd backend
pip install -r requirements.txt

# Frontend  
cd ../frontend
pip install -r requirements.txt
```

### 2. Setup Environment
Create `.env` in backend/:
```env
PINECONE_API_KEY=your_key_here
GROQ_API_KEY=your_key_here  
GOOGLE_API_KEY=your_key_here
```

### 3. Add the Book
Place `100M_Dollar_Offers.pdf` in `backend/PDF/`

### 4. Initialize System
```bash
cd backend
python main.py  # Setup embeddings
```

### 5. Run Services
```bash
# Terminal 1 - Backend
cd backend
python app.py

# Terminal 2 - Frontend  
cd frontend
streamlit run streamlit.py
```

## 🎯 How It Works

1. **Document Processing**: PDF loaded and chunked intelligently
2. **Embedding Creation**: Google's embedding-001 model 
3. **Vector Storage**: Pinecone stores 768-dim embeddings
4. **Smart Retrieval**: MMR algorithm finds diverse, relevant chunks
5. **Response Generation**: Groq's Llama3-70B creates contextualized answers

## 💡 Sample Questions

- "What is the Grand Slam Offer?"
- "How to price your offers?"
- "What makes an offer irresistible?"
- "How to add value without adding cost?"
- "What are the 4 levers of value?"

## 🔧 Configuration

Key settings in `config.py`:
- **Chunk Size**: 1000 tokens
- **Overlap**: 200 tokens  
- **Retrieval**: Top 3 results with MMR
- **Temperature**: 0.3 for consistent responses

## 🚀 Deployment

Deploy to Render with one click using `render.yaml`

## 📊 Performance

- **Embedding Dimension**: 768
- **Average Response**: 2-3 seconds
- **Retrieval Accuracy**: High with MMR
- **Context Window**: 3 most relevant chunks

Built with ❤️ for entrepreneurs learning from Alex Hormozi
