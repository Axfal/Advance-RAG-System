import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Pinecone Config
PINECONE_INDEX_NAME = "hormozi-100m-rag"
PINECONE_ENVIRONMENT = "gcp-starter"

# Model Config
EMBEDDING_MODEL = "models/embedding-001"
LLM_MODEL = "llama3-70b-8192"

# Chunk Config
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
