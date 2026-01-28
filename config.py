"""Configuration settings for the RAG pipeline."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
EVAL_DIR = BASE_DIR / "eval"

# Ensure directories exist
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# Vector Store Selection: "chroma" or "mongodb"
VECTOR_STORE = os.getenv("VECTOR_STORE", "chroma")

# ChromaDB Configuration (local, secure)
CHROMA_DIR = DATA_DIR / "chroma"
CHROMA_COLLECTION_NAME = "vendor_contracts"

# MongoDB Configuration (cloud, optional)
MONGO_DB_URL = os.getenv("MONGO_DB_URL")
MONGO_DB_NAME = "vendor_contracts_rag"
MONGO_COLLECTION_NAME = "documents"
MONGO_INDEX_NAME = "vector_index"

# OpenAI Configuration (for embeddings)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

# Anthropic Configuration (for generation)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MODEL = "claude-sonnet-4-20250514"

# SharePoint Configuration
AZURE_TENANT_ID = os.getenv("AZURE_TENANT_ID")
AZURE_CLIENT_ID = os.getenv("AZURE_CLIENT_ID")
O365_SECRET = os.getenv("O365_SECRET")

SHAREPOINT_SITE = "clarifyhealth.sharepoint.com"
SHAREPOINT_SITE_PATH = "/sites/Clarify_Accounting"
SHAREPOINT_FOLDER_PATH = "Accounting/Vendor contracts"

# Chunking Configuration
# Based on A/B testing with Ragas evaluation:
# - Small chunks (800/200) achieved 91.8% faithfulness vs 55.8% for large chunks
# - Context precision was similar (~98% for both)
# See experiment_chunking.py and eval/chunking_experiment_results.json for details
CHUNK_SIZE = 800  # characters (optimized from 1500)
CHUNK_OVERLAP = 200  # characters (optimized from 300)

# Retrieval Configuration
TOP_K = 5  # number of documents to retrieve

# LangSmith Configuration
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "true")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "rag-vendor-contracts")
