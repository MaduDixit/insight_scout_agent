import os
from dotenv import load_dotenv
from langchain_chroma import Chroma # <--- Updated import
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.tools import tool # <--- Needed to make this a tool for the Agent
import chromadb

load_dotenv()

def get_vector_store():
    client = chromadb.HttpClient(host="localhost", port=8000)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma(
        client=client,
        collection_name="agent_memory",
        embedding_function=embeddings,
    )
    return vector_store

@tool
def save_memory(text: str):
    """Saves a piece of text or knowledge into the Agent's memory database."""
    db = get_vector_store()
    doc = Document(page_content=text, metadata={"source": "user_input"})
    db.add_documents([doc])
    return "Memory saved successfully."

@tool
def search_memory(query: str):
    """Searches the Agent's memory database for relevant information."""
    db = get_vector_store()
    results = db.similarity_search(query, k=2)
    if results:
        return "\n".join([doc.page_content for doc in results])
    return "No relevant memories found."