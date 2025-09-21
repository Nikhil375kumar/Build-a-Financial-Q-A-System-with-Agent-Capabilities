# config.py
import os
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

# Groq API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL = "text-embedding-3-small" # Groq's embedding model
LLM_MODEL = "llama-3.1-8b-instant" # Groq's fast and capable model

# Paths
DATA_DIR = r"C:\Users\nikhil kumar\OneDrive\Desktop\Uniqus\dataset"
CHROMA_DB_PATH = "./chroma_db"
CHUNK_SIZE = 1000  # Target size for chunks
CHUNK_OVERLAP = 200  # Overlap between chunks

# Company and Year mapping for agent to understand
COMPANY_MAPPING = {
    "google": "GOOGL", "googl": "GOOGL", "alphabet": "GOOGL",
    "microsoft": "MSFT", "msft": "MSFT",
    "nvidia": "NVDA", "nvda": "NVDA"
}