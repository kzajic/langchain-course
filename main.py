from typing import List

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from langfuse import get_client
from langfuse.langchain import CallbackHandler

from tavily import TavilyClient

callback_handler = CallbackHandler()  

# custom search tool 
# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet
#     Args:
#         query
#     Returns:
#         The search result
#     """
#     print(f"searching for {query}")
#     return tavily.search(query=query)

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str=Field(description="the url of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer:str=Field(description="The agent's answer to the query")
    Sources:List[Source]


llm = ChatOpenAI(model="gpt-4o-mini")
#tools = [search]
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    print("Hello !")
    result = agent.invoke(
        {"messages": HumanMessage(content="What is the weather in Tokyo")},
        config={"callbacks": [callback_handler]},
    )

    print(result)
    get_client().shutdown()
if __name__ == "__main__":
    main()
