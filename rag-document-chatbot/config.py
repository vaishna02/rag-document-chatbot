"""All settings in one place, so you can experiment easily."""
from dotenv import load_dotenv

load_dotenv()  # reads GOOGLE_API_KEY from the .env file

DATA_DIR = "data"                 # put your .pdf / .txt files here
DB_DIR = "chroma_db"              # ChromaDB saves vectors here
COLLECTION = "my_documents"

CHAT_MODEL = "gemini-3.5-flash-lite"       # the LLM that writes answers
EMBEDDING_MODEL = "gemini-embedding-001"  # turns text into vectors

CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 100   # characters shared between neighbouring chunks
TOP_K = 3             # how many chunks to give the LLM
