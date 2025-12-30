from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from typing import Dict, Any

# Import the running agent instance from our agent.py file
from agent import agent_executor 
import requests # For webhook later
import os

# --- Model Context Protocol (MCP) Note ---
# The Pydantic model below (AgentRequest) is a simple version 
# of how tools/APIs define their structure, a key part of the MCP standard.
# ----------------------------------------

class AgentRequest(BaseModel):
    query: str
    webhook_url: str = None # Optional URL for notification

app = FastAPI(
    title="Insight Scout Agent API", 
    description="API for the self-managing research agent."
)

@app.post("/ask", response_model=Dict[str, Any])
async def ask_agent(request: AgentRequest):
    """
    Submits a query to the Agent and runs the full research cycle.
    """
    
    final_response = None
    
    # 1. Run the Agent Logic
    # We use stream_mode="values" to get the full execution chain
    for step in agent_executor.stream(
        {"messages": [HumanMessage(content=request.query)]}, 
        stream_mode="values"
    ):
        last_message = step["messages"][-1]
        
        # We only care about the final AI message
        if last_message.type == "ai":
            final_response = last_message.content

    # 2. Webhook Notification (The "Agent Callback")
    if request.webhook_url and final_response:
        try:
            requests.post(
                request.webhook_url,
                json={"status": "completed", "query": request.query, "result": final_response},
                timeout=5
            )
        except requests.exceptions.RequestException as e:
            # We don't fail the API call if the webhook fails
            print(f"Webhook failed: {e}")

    # 3. Return the Final Answer
    return {"status": "success", "result": final_response}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)