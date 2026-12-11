# main.py
# Purpose: Accept a user prompt, retrieve matching context from local Qdrant, and generate an answer using Gemini

# Import 'os' to read environment variables
import os

# Import 'itemgetter' to extract the "question" string from the input dictionary inside the LCEL chain
from operator import itemgetter

# Import 'load_dotenv' to load GOOGLE_API_KEY and Qdrant settings from .env
from dotenv import load_dotenv

# Import 'ChatPromptTemplate' to structure the RAG instructions and context placeholders
from langchain_core.prompts import ChatPromptTemplate

# Import 'RunnablePassthrough' to pass input keys forward while attaching retrieved "context"
from langchain_core.runnables import RunnablePassthrough

# Import 'StrOutputParser' to convert the LLM's AIMessage into a clean plain-text string
from langchain_core.output_parsers import StrOutputParser

# Import Gemini embedding and chat LLM classes
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# Import 'QdrantVectorStore' to query the existing Qdrant collection on port 6333
from langchain_qdrant import QdrantVectorStore

# Load environment variables from .env
load_dotenv()

# Configure Qdrant connection settings
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "medium_docs")


def format_docs(docs):
    """Combine retrieved LangChain Document objects into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain():
    """Connect to existing Qdrant collection and assemble the LCEL RAG chain."""
    # 1. Initialize the exact same embedding model used during ingestion so query vectors match stored vectors
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    # 2. Initialize the Gemini chat model for answer generation
    # Parameter 'model': uses 'gemini-3.5-flash-lite'
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

    # 3. Connect to the existing Qdrant collection without re-uploading documents
    # Parameter 'embedding': model used to embed the user's question before similarity search
    # Parameter 'collection_name': name of the populated Qdrant collection
    # Parameter 'url': local Docker Qdrant REST endpoint on port 6333
    vectorstore = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        url=QDRANT_URL,
    )

    # 4. Create a retriever that fetches the top 3 most similar chunks from Qdrant
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 5. Define the prompt template grounding Gemini strictly in the retrieved Qdrant context
    prompt_template = ChatPromptTemplate.from_template(
        """Answer the question based only on the following context:
{context}

Question: {question}
Provide a clear, detailed answer:"""
    )

    # 6. Assemble the declarative LCEL pipeline:
    #    - Takes {"question": "..."}
    #    - Adds "context" by piping "question" -> retriever -> format_docs
    #    - Formats the prompt -> invokes gemini-3.5-flash-lite -> parses output to plain text
    rag_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return rag_chain


if __name__ == "__main__":
    # Build the RAG chain once at startup
    chain = build_rag_chain()

    # Read a prompt from the user in the terminal (falls back to a default test question if left blank)
    user_prompt = "What is Pinecone in machine learning?"

    print("\nSearching Qdrant and generating answer...\n")

    # Invoke the LCEL chain with the user's prompt and print the final response
    answer = chain.invoke({"question": user_prompt})
    print("Answer:")
    print(answer)