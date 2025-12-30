import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# 1. Load environment variables from .env file
load_dotenv()

# 2. Check if the key is available
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found. Please check your .env file.")

# 3. Initialize the LLM (The Brain)
# The ChatOpenAI class automatically uses the OPENAI_API_KEY environment variable.
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 4. Simple Test (Chain)
prompt = ChatPromptTemplate.from_template("What is the most famous nickname for the state of Texas? Answer in one word.")
chain = prompt | llm

# 5. Execution (Run this to test your API key)
print("Agent is warming up...")
response = chain.invoke({})
print(f"Test Response: {response.content}")
print("\nLLM initialized successfully and test complete!")