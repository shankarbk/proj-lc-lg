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

## Streamlit UI (https://streamlit.io/)
Streamlit is an open-source Python framework that lets you turn Python scripts into interactive web applications and dashboards without writing any HTML, CSS, or JavaScript  

- its not for production use

- (https://docs.streamlit.io/) Streamlit is the open-source, agent-native data app framework. Turn your data into interactive apps and dashboards, written in plain Python by you or your coding agent. There's no frontend or API layer to write: Streamlit handles the interface, state, caching, sign-in, theming, and upgrades.

- Built primarily for data scientists, machine learning engineers, and AI developers, the official Streamlit framework handles the user interface, state management, and deployment automatically so you can focus purely on your Python logic.