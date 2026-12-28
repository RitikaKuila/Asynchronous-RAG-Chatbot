
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_qdrant import QdrantVectorStore


# Step 1: Load API key from .env
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file!")


# Step 2: Initialize Gemini embeddings
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY
)


# Step 3: Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    google_api_key=GOOGLE_API_KEY
)


# Step 4: Connect to existing Qdrant collection
vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_rag",
    embedding=embedding_model
)


# Step 5: Process user query
def process_query(query: str):

    print("\nSearching Chunks:", query)

    # Retrieve relevant chunks
    search_results = vector_db.similarity_search(
        query,
        k=4
    )

    # Prepare context
    context = "\n\n".join(
        [f"Page Content: {result.page_content}"
         for result in search_results]
    )

    # Create system prompt
    System_Prompt = f"""
    You are a helpful AI Assistant who answers user queries.

    Answer only using the following context.

    If the answer is not available in the context, say:
    "I could not find this information in the provided documents."

    Context:
    {context}
    """

    # Send query to Gemini
    response = llm.invoke(
        f"{System_Prompt}\n\nUser Question: {query}"
    )

    # Extract answer
    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            block["text"]
            for block in answer
            if isinstance(block, dict) and block.get("type") == "text"
        )

    print("\nBot:", answer)

    return answer
