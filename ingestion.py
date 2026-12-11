# Step 2
# Injest our "medium_data.txt" in vector DB using langchian by LangChain Document object, 
# split this object ("medium_data.txt") with a LangChain text splitter into smaller chunks, and embed those chunks and turn them into vectors store.
# Doc link : https://docs.pinecone.io/integrations/langchain#key-concepts

# Not using this (from langchain_community.document_loaders import TextLoader) library because Its suset by 2026 - depricated

# Not usig this (from langchain_unstructured import UnstructuredLoader) as well because its heavy libraru just to split "text" data.
# TextLoader + RecursiveCharacterTextSplitter (from langchain_text_splitters import RecursiveCharacterTextSplitter) is much faster and avoids heavy unstructured dependencies

import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

if __name__ == "__main__":
    print("ingestion...")

    # 1. Load the text file into a LangChain Document
    with open("medium_data.txt", "r", encoding="utf-8") as f:
        text = f.read()

    documents = [Document(page_content=text, metadata={"source": "medium_data.txt"})]

    # 2. Split into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=0
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    # 3. Initialize embeddings (reads GOOGLE_API_KEY from environment automatically)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        output_dimensionality=1536,
    )

    # 4. Embed and upload to Pinecone (requires PINECONE_API_KEY in environment)
    vectorstore = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=os.environ["INDEX_NAME"]
    )
    print("Ingestion complete!")