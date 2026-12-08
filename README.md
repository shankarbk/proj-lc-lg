1. install ollama 
2. verify installation ---> ollama
2. select local llm models of which suits your needs
3. download llm model locally ---> ollama pull gemma3:270m (https://ollama.com/library/gemma3)
4. check whether downloaded ---> ollama list
5. run the llm model locally ---> ollama run gemma3:270m 
6. run your python code with changes (uv add langchain-ollama)
7. To consume the model locally via python code , we need to start the ollama server ---> ollama serve
