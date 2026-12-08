from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

load_dotenv()

# 1. Specify the model name explicitly
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)
tools = [TavilySearch()]
agent = create_agent(llm, tools)


def main():
    print("Hello from langchain")

    # Search weather for specific location (Run : Iteration 1)
    # result = agent.invoke({"messages": [HumanMessage(content="What is the weather in Bangalore now?")]})
    # print(result)

    # Search job openings for lang-chain developer (Run : Iteration 2)
    result = agent.invoke({"messages": [HumanMessage(content="Search for 3 job openings for lang-chain developer in linkedin bengaluru")]} )
    print(result)


if __name__ == "__main__":
    main()