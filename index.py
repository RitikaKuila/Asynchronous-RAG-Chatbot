import time
from qdrant_client import QdrantClient
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore


# Step 1: Load Gemini API key
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file!")


# Step 2: Load PDF
PDF_PATH = Path(__file__).resolve().parent / "nodejs.pdf"

if not PDF_PATH.exists():
    raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

loader = PyPDFLoader(str(PDF_PATH))
documents = loader.load()

print("PDF loaded successfully!")
print("Total pages:", len(documents))


# Step 3: Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))


# Step 4: Initialize Gemini embeddings
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY
)


# Step 5: Store chunks in Qdrant
# Step 5: Connect to Qdrant and index safely

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "learning_rag"
BATCH_SIZE = 5

client = QdrantClient(url=QDRANT_URL)

# Check whether collection already exists
if client.collection_exists(COLLECTION_NAME):

    print("Existing collection found. Resuming indexing...")

    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embedding_model,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME
    )

    # Count already indexed chunks
    indexed_count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

else:
    print("Creating new Qdrant collection...")

    indexed_count = 0
    vector_store = None

print("Already indexed:", indexed_count)

# Process only chunks that are not yet indexed
remaining_chunks = chunks[indexed_count:]

for start in range(0, len(remaining_chunks), BATCH_SIZE):

    batch = remaining_chunks[start:start + BATCH_SIZE]

    while True:
        try:
            if vector_store is None:
                vector_store = QdrantVectorStore.from_documents(
                    documents=batch,
                    embedding=embedding_model,
                    url=QDRANT_URL,
                    collection_name=COLLECTION_NAME
                )
            else:
                vector_store.add_documents(batch)

            break

        except Exception as error:
            error_message = str(error)

            if "429" in error_message or "RESOURCE_EXHAUSTED" in error_message:
                print("\nGemini rate limit reached.")
                print("Waiting 65 seconds before retrying...")
                time.sleep(65)
            else:
                raise error

    indexed_count += len(batch)

    print(f"Indexed {indexed_count}/{len(chunks)} chunks")

    # Pause between batches to respect the free-tier limit
    time.sleep(5)

print("\nPDF indexing completed successfully!")
print("Total indexed chunks:", indexed_count)
print("Collection name:", COLLECTION_NAME)