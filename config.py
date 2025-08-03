import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'a_very_secret_key_that_you_should_change'
    UPLOAD_FOLDER = os.path.join(os.getcwd(), 'storage', 'uploads')

    # Ensure upload folder exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # RAG settings
    TEXT_CHUNK_SIZE = 256  # tokens (you can tune)
    TEXT_CHUNK_OVERLAP = 50  # tokens
    EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


    # Pinecone settings
    PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
    PINECONE_ENVIRONMENT = os.environ.get("PINECONE_ENVIRONMENT")
    PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "doc-chat-index") # Default name if not set
    PINECONE_DIMENSION = 384 # Dimension of 'all-MiniLM-L6-v2' embeddings
    PINECONE_METRIC = "cosine" # Cosine similarity is common for embeddings

    # LLM API settings (choose one based on your .env and requirements.txt)
    # --- Google Gemini ---
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
    GEMINI_GENERATION_MODEL = "gemini-1.5-flash"

    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")

