## Repo info :
- In this repo, we're implementing the RAG
- we we use gemini embedding engine (embedding model)
- we store vectors locally using Qdrant vector DB as container running in docker desktop
- docker pull qdrant/qdrant
- docker run -p 6333:6333 qdrant/qdrant
- go to browser open http://localhost:6333/dashboard