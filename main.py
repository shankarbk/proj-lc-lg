from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from typing import List
from pydantic import BaseModel, Field


load_dotenv()


# These are the source for which the answer is generated. This is useful for citing the sources in the answer.
class Source(BaseModel):
    """Schema for a source used by the agent"""
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(description="List of sources used to generate the answer")


# 1. Specify the model name explicitly
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain")

    # Search weather for specific location (Run : Iteration 1)
    # result = agent.invoke({"messages": [HumanMessage(content="What is the weather in Bangalore now?")]})
    # print(result)

    # Search job openings for lang-chain developer (Run : Iteration 2)
    result = agent.invoke({"messages": [HumanMessage(content="Search for 3 job openings for lang-chain developer in linkedin bengaluru")]} )
    print(result)
    # see the result in https://smith.langchain.com/

if __name__ == "__main__":
    main()