from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


@tool
def search(query: str) -> str:
    """
    A simple tool that search over internet
    Args:
        query (str): The search query
    Returns:
        str: The search result
    """
    print(f"Searching for: {query}")
    return "Bangalore weather is Cloudy."


# 1. Specify the model name explicitly
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temprature=0)
tools = [search]
agent = create_agent(llm, tools)


def main():
    print("Hello from langchain")
    # 2. Pass the input as a dictionary with the "messages" key
    result = agent.invoke({"messages": [HumanMessage(content="What is the weather in Bangalore?")]})
    print(result)


if __name__ == "__main__":
    main()