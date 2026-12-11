## Repo info :
- In this repo, we're implementing the RAG
- To create RAG, we need some data( Ex: https://medium.com/@EjiroOnose/vector-database-what-is-it-and-why-you-should-know-it-ae7e7dca82a4. 
- The above link's  data not used to train the LLM
- Data examples (Employee & HR Data/ Financial & Accounting Data/Operational & Product Data)
- Vector DB we're using : pinecone DB (free tier) -https://login.pinecone.io/
- RAG is very helpful to get response from any internal data.

- text splitter allows us to take text, which is large, and to split it into chunks.(uv add langchain-text-splitters)
- Text splitters helps with long pieces of text. These texts have tons of tokens, If send them directly to the LLM our request will probably fail because it surpassed the token limitation the model enforces. (Ex : GPT-3.5, have 4K tokens limitation.) - https://docs.langchain.com/oss/python/integrations/splitters

- Embedding model or encoder : it takes inputs as text and outputs vectors in an embeddings vector space. we'll use the cheapest google gemini embedding model : gemini-embedding-001

- We need to store these vectors somewhere, We need persistent storage. We want the ability to search in the vector space for closest vectors of the current one. We also want to be able to add new vectors to the vector space. So, all of this is being handled by the vector databases that does all the work for us that is `pinecone` - https://login.pinecone.io/

# What is the primary purpose of CharacterTextSplitter with chunk_size=1000 and chunk_overlap=0 in the RAG pipeline?
- To break large documents into smaller, manageable pieces for embedding
- CharacterTextSplitter divides documents into chunks of specified size (1000 characters) to ensure each piece fits within embedding model token limits. The chunk_overlap=0 means no overlapping content between consecutive    chunks, creating clean boundaries for retrieval.

# In the context of RAG ingestion, what role do OpenAIEmbeddings/GoogleGenerativeAIEmbeddings serve?
- They convert text chunks into high-dimensional vector representations
- OpenAIEmbeddings transform text chunks into dense numerical vectors that capture semantic meaning. These embeddings enable similarity search in the vector store, allowing retrieval of relevant document chunks based on   query similarity.

# What happens when you call PineconeVectorStore.from_documents(docs, embeddings, index_name="rag-index")?
- It creates embeddings for documents and stores both vectors and metadata in Pinecone
- This method processes each document by generating embeddings using the provided embedding model, then stores both the vector representations and document metadata (including original text content) in the specified   Pinecone index for later retrieval.

# What is the purpose of vectorstore.as_retriever() in the retrieval chain?
- It converts the vector store into a retriever interface for document search
- as_retriever() transforms the PineconeVectorStore into a retriever object that can perform similarity searches. This retriever interface standardizes how the retrieval chain queries the vector database for relevant documents.

# What does create_stuff_documents_chain(llm, retrieval_qa_chat_prompt) accomplish?
- It creates a chain that combines retrieved documents with the LLM and prompt
- This function creates a chain that takes retrieved documents, "stuffs" them into the prompt template as context, and passes everything to the LLM. It handles the document formatting and prompt construction automatically.

# In the retrieval chain, what happens when you invoke with {"input": query}?
- The query is embedded, similar documents are retrieved, and both are sent to the LLM
- The retrieval chain first embeds the query, searches for similar document chunks in Pinecone, retrieves the most relevant ones, combines them with the query in the prompt template, and sends everything to the LLM for a contextual response.

# Why is the environment variable INDEX_NAME used instead of hardcoding the Pinecone index name?
- It allows flexible deployment across different environments (dev, staging, production)
- Using environment variables enables the same code to work with different Pinecone indexes across various deployment environments. Developers can use a test index locally while production uses a different index, all without code changes.




