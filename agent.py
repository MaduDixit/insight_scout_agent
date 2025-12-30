from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

# Import our custom tools
from tools import search_web
from memory import save_memory, search_memory

# 1. Load Secrets
load_dotenv()

# 2. Setup the Brain
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 3. Equip the Tools
# We need to wrap the simple search function as a LangChain Tool first
from langchain_core.tools import Tool

search_tool = Tool(
    name="web_search",
    func=search_web, # Note: DuckDuckGoRun is already a tool, but we wrap for safety
    description="Search the web for current information."
)

tools = [search_tool, save_memory, search_memory]

# 4. Create the Agent (The Graph)
# This creates a "ReAct" loop: Thought -> Act -> Observe -> Repeat
agent_executor = create_react_agent(llm, tools)

# 5. Run the Agent
if __name__ == "__main__":
    print("Agent Starting...\n")
    
    # The Goal: A multi-step task
    user_input = "Find out who is the current CEO of OpenAI, and save it to my memory."
    
    # We stream the steps so you can see the "Thought Process"
    for step in agent_executor.stream({"messages": [HumanMessage(content=user_input)]}, stream_mode="values"):
        # This just prints the last message from the agent at each step
        last_message = step["messages"][-1]
        print(f"--- {last_message.type.upper()} ---")
        print(last_message.content)
        print("-------------------\n")