# Step 3: Retrieval Pipeline (RAG - Retrieval-Augmented Generation)
# This script compares 3 approaches inside __main__:
# Option 1: Raw LLM invocation without RAG (relies purely on the model's pre-trained knowledge)
# Option 2: RAG implementation WITHOUT LCEL (manual step-by-step retrieval and generation)
# Option 3: RAG implementation WITH LCEL (declarative pipe '|' syntax — recommended approach)

# Import 'os' to read environment variables (INDEX_NAME, GOOGLE_API_KEY, PINECONE_API_KEY)
import os

# Import 'itemgetter' to extract a specific key (e.g., "question") from an input dictionary inside an LCEL chain
from operator import itemgetter

# Import 'load_dotenv' to read key-value pairs from your local .env file into os.environ
from dotenv import load_dotenv

# Import 'ChatPromptTemplate' to create reusable prompt templates with {context} and {question} placeholders
from langchain_core.prompts import ChatPromptTemplate

# Import 'HumanMessage' to wrap a plain user query string into a structured chat message for the LLM
from langchain_core.messages import HumanMessage

# Import 'RunnablePassthrough' to pass the input dictionary through an LCEL chain while adding new keys via .assign()
from langchain_core.runnables import RunnablePassthrough

# Import 'StrOutputParser' to automatically extract a clean plain-text string from an LLM's AIMessage response
from langchain_core.output_parsers import StrOutputParser

# Import Gemini wrappers: one for text-to-vector embeddings and one for chat text generation
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# Import 'PineconeVectorStore' to connect to an existing Pinecone index and run vector similarity searches
from langchain_pinecone import PineconeVectorStore

# Load environment variables from the .env file in your project root into os.environ
load_dotenv()

# Print a status message to indicate that models and vector store connections are starting up
print("Initializing components...")

# Initialize the Gemini embedding model to convert search queries into numerical vectors
# Parameter 'model': specifies the exact embedding model used during Step 2 ingestion so vector spaces match
# Parameter 'output_dimensionality': forces 1536-dimension vectors to match your Pinecone index configuration
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    output_dimensionality=1536,
)

# Initialize the Gemini chat model responsible for generating final natural-language answers
# Parameter 'model': selects the active 'gemini-3.5-flash-lite' model (uses fixed server-side sampling defaults)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Connect to your existing Pinecone vector index in read/query mode (does not upload or overwrite documents)
# Parameter 'index_name': reads the target Pinecone index name from the INDEX_NAME environment variable
# Parameter 'embedding': supplies the embedding model used to vectorize incoming query text before searching
vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings,
)

# Convert the Pinecone vector store into a standard LangChain Retriever interface
# Parameter 'search_kwargs': passes search settings to Pinecone; '{"k": 3}' fetches the top 3 closest chunks
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Define the RAG prompt template instructing the LLM to answer strictly from retrieved context
# Method '.from_template()': parses the string and automatically registers {context} and {question} as input variables
prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    {context}
    Question: {question}
    Provide a detailed answer:"""
)


# Define a helper function that converts a list of retrieved Document objects into one formatted string
# Parameter 'docs': receives a list[Document] returned by retriever.invoke()
def format_docs(docs):
    """Format retrieved documents into a single string."""
    # Extract '.page_content' from each Document and join them with double newlines (\n\n) into one context block
    return "\n\n".join(doc.page_content for doc in docs)


# ============================================================================
# Option 2 Function: RAG Implementation WITHOUT LCEL (Manual Step-by-Step)
# ============================================================================
# Define a manual retrieval pipeline function that accepts a user question string
# Parameter 'query': the user's question as a plain string (str)
def retrieval_chain_without_lc(query: str):
    """
    Simple retrieval chain without LCEL (LangChain Expression Language).
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    - Difficult to track in LangSmith
    """
    # Step 1: Embed 'query' into a 1536-dim vector and retrieve the top 3 matching Document chunks from Pinecone
    docs = retriever.invoke(query)

    # Step 2: Combine the 3 retrieved Document objects into a single newline-separated context string
    context = format_docs(docs)

    # Step 3: Fill the {context} and {question} placeholders in prompt_template to create chat message objects
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Send the formatted prompt messages to the Gemini LLM and wait for the AIMessage response
    response = llm.invoke(messages)

    # Step 5: Extract and return the clean plain-text string ('.text' avoids raw content block lists)
    return response.text


# ============================================================================
# Option 3 Function: RAG Implementation WITH LCEL (Recommended Approach)
# ============================================================================
# Define a factory function that constructs and returns a composable LCEL Runnable chain
# Takes no arguments because the user's {"question": "..."} input is passed later when calling .invoke()
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    # Build the declarative pipeline by chaining Runnables left-to-right with the pipe '|' operator
    retrieval_chain = (
        # Keep the incoming {"question": "..."} dict intact and add a new "context" key to it
        # Parameter 'context': sub-chain that extracts "question" -> queries Pinecone -> formats docs into a string
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        # Pipe the enriched {"question": "...", "context": "..."} dict into the prompt template
        | prompt_template
        # Pipe the formatted prompt messages into the Gemini chat model
        | llm
        # Pipe the LLM's AIMessage output into StrOutputParser to return a clean plain-text string
        | StrOutputParser()
    )
    # Return the assembled Runnable chain so the caller can run .invoke(), .stream(), or .ainvoke()
    return retrieval_chain


# Standard Python entry-point guard ensuring test runs execute only when running this file directly
if __name__ == "__main__":
    # Print status message before executing the three comparison runs
    print("Retrieving...")

    # Define the test query used across all three options for side-by-side comparison
    query = "what is Pinecone in machine learning?"

    # ========================================================================
    # Option 1: Raw invocation without RAG (LLM relies purely on pre-trained memory)
    # ========================================================================
    # Print a 70-character '=' separator line for clean console output
    print("\n" + "=" * 70)
    # Print section header for Option 1
    print("OPTION 1: Raw LLM Invocation (No RAG)")
    # Print closing separator line
    print("=" * 70)

    # Wrap 'query' in a HumanMessage list and call the LLM directly without Pinecone retrieval
    result_raw = llm.invoke([HumanMessage(content=query)])

    # Print output label
    print("\nAnswer:")
    # Print the clean plain-text answer using '.text'
    print(result_raw.text)

    # ========================================================================
    # Option 2: RAG implementation WITHOUT LCEL (uses Pinecone retrieved context)
    # ========================================================================
    # Print separator line for Option 2
    print("\n" + "=" * 70)
    # Print section header for Option 2
    print("OPTION 2: RAG Without LCEL")
    # Print closing separator line
    print("=" * 70)

    # Run the manual step-by-step RAG function using Pinecone context
    result_without_lcel = retrieval_chain_without_lc(query)

    # Print output label
    print("\nAnswer:")
    # Print the grounded string returned by retrieval_chain_without_lc()
    print(result_without_lcel)

    # ========================================================================
    # Option 3: RAG implementation WITH LCEL (Better Approach)
    # ========================================================================
    # Print separator line for Option 3
    print("\n" + "=" * 70)
    # Print section header for Option 3
    print("OPTION 3: RAG With LCEL - Better Approach")
    # Print closing separator line
    print("=" * 70)
    # Print a summary of LCEL advantages
    print("Why LCEL is better:")
    print("- More concise and declarative")
    print("- Built-in streaming: chain.stream()")
    print("- Built-in async: chain.ainvoke()")
    print("- Easy to compose with other chains")
    print("- Better for production use")
    # Print closing separator line
    print("=" * 70)

    # Build and return the compiled LCEL Runnable chain
    chain_with_lcel = create_retrieval_chain_with_lcel()

    # Execute the LCEL chain by passing a dictionary matching the expected "question" key
    result_with_lcel = chain_with_lcel.invoke({"question": query})

    # Print output label
    print("\nAnswer:")
    # Print the final plain-text string produced by StrOutputParser()
    print(result_with_lcel)