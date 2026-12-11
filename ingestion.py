# ingest.py
# Purpose: Ensure the Qdrant collection exists, split text into chunks, generate Gemini embeddings, and store them

# Import 'os' to read environment variables
import os

# Import 'load_dotenv' to load GOOGLE_API_KEY and Qdrant settings from .env
from dotenv import load_dotenv

# Import 'Document' to wrap raw text and source metadata into a LangChain Document object
from langchain_core.documents import Document

# Import 'RecursiveCharacterTextSplitter' to split large documents into smaller overlapping chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import 'GoogleGenerativeAIEmbeddings' to convert text chunks into numerical vectors via Gemini
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Import 'QdrantVectorStore' to connect LangChain to Qdrant and upload embedded documents
from langchain_pinecone import PineconeVectorStore  # (Not used here; replaced by QdrantVectorStore below)
from langchain_qdrant import QdrantVectorStore

# Import 'QdrantClient' and models to verify/create the collection before uploading
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# Load environment variables from .env
load_dotenv()

# Configure Qdrant connection settings
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "medium_docs")
VECTOR_SIZE = 3072


def ingest_documents():
    """Load data, ensure collection exists, split text, embed, and upsert into Qdrant."""
    print("Starting ingestion into local Qdrant...")

    # 1. Read the source text file from disk
    with open("medium_data.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # Wrap the raw string inside a LangChain Document with source metadata
    documents = [Document(page_content=text, metadata={"source": "medium_data.txt"})]

    # 2. Split the Document into 1000-character chunks with 150-character overlap to preserve context across boundaries
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split document into {len(chunks)} chunks.")

    # 3. Initialize the Gemini embedding model (uses GOOGLE_API_KEY from environment)
    # Parameter 'model': specifies 'models/gemini-embedding-001' (outputs 3072-dimensional vectors)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    # 4. Connect to Qdrant and create the collection if it hasn't been created yet
    client = QdrantClient(url=QDRANT_URL)
    if not client.collection_exists(collection_name=COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        print(f"Created missing collection '{COLLECTION_NAME}'.")

    # 5. Initialize QdrantVectorStore bound to our client and collection
    # Parameter 'client': active QdrantClient connected to localhost:6333
    # Parameter 'collection_name': target Qdrant collection where vectors will be stored
    # Parameter 'embedding': embedding model used to convert each chunk into a vector
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    # Embed all chunks and upload them into Qdrant
    vectorstore.add_documents(documents=chunks)
    print(f"Ingestion complete! Stored {len(chunks)} vectors in '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    ingest_documents()