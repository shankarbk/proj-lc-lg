# index.py
# Purpose: Create a vector index (Collection) in your local Docker Qdrant DB on port 6333

# Import 'os' to read QDRANT_URL and QDRANT_COLLECTION_NAME from environment variables
import os

# Import 'load_dotenv' to load variables from your local .env file into os.environ
from dotenv import load_dotenv

# Import 'QdrantClient' to connect directly to Qdrant and manage collections
from qdrant_client import QdrantClient

# Import 'Distance' (similarity metric) and 'VectorParams' (vector size & config)
from qdrant_client.models import Distance, VectorParams

# Load environment variables from .env into os.environ
load_dotenv()

# Read the Qdrant server URL (defaults to local Docker port 6333 if not set in .env)
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

# Read the target collection (index) name from .env
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "medium_docs")

# Set the vector size to 3072 to match the default output dimensions of 'models/gemini-embedding-001'
VECTOR_SIZE = 3072


def create_qdrant_index():
    """Create a new Qdrant collection if it does not already exist."""
    # Connect to the Qdrant instance running in Docker Desktop on port 6333
    # Parameter 'url': points the client to the local Qdrant REST API endpoint
    client = QdrantClient(url=QDRANT_URL)

    # Check if the collection already exists so re-running this script does not raise an error
    if client.collection_exists(collection_name=COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists at {QDRANT_URL}.")
        return

    # Create the vector collection in Qdrant
    # Parameter 'collection_name': unique name for this vector index
    # Parameter 'vectors_config': defines vector dimension ('size') and similarity metric ('distance')
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE,
        ),
    )
    print(f"Successfully created Qdrant collection '{COLLECTION_NAME}' (size={VECTOR_SIZE}, metric=COSINE).")


if __name__ == "__main__":
    create_qdrant_index()