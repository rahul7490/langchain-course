from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="URL of the source")

class AgentResponse(BaseModel):
    """Schema for a response from the agent"""
    answer:str = Field(description="Answer of the agent")
    sources: List[Source] = Field(default_factory=list, description="list of Sources to generate answer")



llm = ChatOpenAI(model="gpt-5")
tools = [TavilySearch()]
agent = create_agent(model=llm,tools=tools, response_format=AgentResponse)

def main() -> None:
    print("Hello from langchain-course!")
    result = agent.invoke({"messages":HumanMessage(content="search for 3 job postings for an ai engineer in Bengaluru in Linkedin")})
    print(result)

if __name__ == "__main__":
    main()